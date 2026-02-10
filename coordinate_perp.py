"""
Data Preparation Script for Coordinate Mapping Model
Converts coordinate pairs from top view to door2 view with fridge bbox context
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import pickle


class CoordinateDatasetBuilder:
    def __init__(self, root_folders: List[str]):
        """
        Initialize dataset builder
        
        Args:
            root_folders: List of paths to folders containing coords.json and door2 detections
        """
        self.root_folders = root_folders
        self.samples = []
        
    def extract_fridge_bbox(self, detection_path: str) -> Dict[str, float]:
        """
        Extract fridge bounding box from detection JSON
        
        Args:
            detection_path: Path to detection JSON file
            
        Returns:
            Dictionary with bbox coordinates (x1, y1, x2, y2, width, height, center_x, center_y)
        """
        try:
            with open(detection_path, 'r') as f:
                data = json.load(f)
            
            # Get the first refrigerator detection (assuming one fridge per image)
            if 'detections' in data and 'refrigerators' in data['detections']:
                fridges = data['detections']['refrigerators']
                if len(fridges) > 0:
                    bbox = fridges[0]['bbox']
                    size = fridges[0]['size']
                    center = fridges[0]['center']
                    
                    return {
                        'x1': bbox['x1'],
                        'y1': bbox['y1'],
                        'x2': bbox['x2'],
                        'y2': bbox['y2'],
                        'width': size['width'],
                        'height': size['height'],
                        'center_x': center['x'],
                        'center_y': center['y']
                    }
        except Exception as e:
            print(f"Error reading detection file {detection_path}: {e}")
        
        # Return default bbox if not found
        return {
            'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0,
            'width': 0, 'height': 0, 'center_x': 0, 'center_y': 0
        }
    
    def process_folder(self, folder_path: str):
        """
        Process a single folder containing coords.json
        
        Args:
            folder_path: Path to folder
        """
        coords_file = os.path.join(folder_path, 'coords.json')
        
        if not os.path.exists(coords_file):
            print(f"coords.json not found in {folder_path}")
            return
        
        # Load coords.json
        with open(coords_file, 'r') as f:
            coords_data = json.load(f)
        
        # Process each entry
        for entry in coords_data:
            file1_path = entry['file1_path']  # door2 image path
            file2_path = entry['file2_path']  # top image path
            
            # Extract frame name from door2 path
            frame_name = Path(file1_path).stem  # e.g., "frame_000206"
            
            # Construct detection file path
            door2_folder = os.path.join(folder_path, 'door2')
            detection_file = os.path.join(door2_folder, f"{frame_name}_detections.json")
            
            # Get fridge bbox
            fridge_bbox = self.extract_fridge_bbox(detection_file)
            
            # Process each coordinate pair
            image1_coords = entry['image1_coordinates']  # door2 coords
            image2_coords = entry['image2_coordinates']  # top coords
            
            # Match coordinates by number
            for coord1 in image1_coords:
                # Find matching coordinate in top view
                coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                
                if coord2 is not None:
                    # Create training sample
                    sample = {
                        # Input: top view coordinates + fridge bbox features
                        'top_x': coord2['x'],
                        'top_y': coord2['y'],
                        'fridge_x1': fridge_bbox['x1'],
                        'fridge_y1': fridge_bbox['y1'],
                        'fridge_x2': fridge_bbox['x2'],
                        'fridge_y2': fridge_bbox['y2'],
                        'fridge_width': fridge_bbox['width'],
                        'fridge_height': fridge_bbox['height'],
                        'fridge_center_x': fridge_bbox['center_x'],
                        'fridge_center_y': fridge_bbox['center_y'],
                        
                        # Output: door2 view coordinates
                        'door2_x': coord1['x'],
                        'door2_y': coord1['y'],
                        
                        # Metadata
                        'frame_name': frame_name,
                        'point_number': coord1['number']
                    }
                    
                    self.samples.append(sample)
    
    def build_dataset(self):
        """
        Build dataset from all folders
        """
        print(f"Processing {len(self.root_folders)} folders...")
        
        for folder in self.root_folders:
            if os.path.exists(folder):
                print(f"Processing: {folder}")
                self.process_folder(folder)
            else:
                print(f"Folder not found: {folder}")
        
        print(f"\nTotal samples collected: {len(self.samples)}")
    
    def prepare_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert samples to numpy arrays for training
        
        Returns:
            X: Input features (N, 10) - [top_x, top_y, bbox features...]
            y: Output coordinates (N, 2) - [door2_x, door2_y]
        """
        if len(self.samples) == 0:
            raise ValueError("No samples found. Run build_dataset() first.")
        
        # Feature selection - using subset of features for small model
        X = []
        y = []
        
        for sample in self.samples:
            # Input features: top coords + fridge bbox (6 features for simplicity)
            features = [
                sample['top_x'],
                sample['top_y'],
                sample['fridge_x1'],
                sample['fridge_y1'],
                sample['fridge_x2'],
                sample['fridge_y2']
            ]
            
            # Output: door2 coordinates
            target = [
                sample['door2_x'],
                sample['door2_y']
            ]
            
            X.append(features)
            y.append(target)
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        print(f"\nDataset shape:")
        print(f"  Input (X): {X.shape}")
        print(f"  Output (y): {y.shape}")
        
        return X, y
    
    def compute_statistics(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Compute normalization statistics
        
        Args:
            X: Input features
            y: Output targets
            
        Returns:
            Dictionary with mean and std for inputs and outputs
        """
        stats = {
            'X_mean': X.mean(axis=0),
            'X_std': X.std(axis=0) + 1e-8,  # Add small epsilon to avoid division by zero
            'y_mean': y.mean(axis=0),
            'y_std': y.std(axis=0) + 1e-8
        }
        
        print("\nNormalization Statistics:")
        print(f"  X mean: {stats['X_mean']}")
        print(f"  X std: {stats['X_std']}")
        print(f"  y mean: {stats['y_mean']}")
        print(f"  y std: {stats['y_std']}")
        
        return stats
    
    def save_dataset(self, output_dir: str = './dataset'):
        """
        Save dataset and statistics
        
        Args:
            output_dir: Directory to save dataset files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get arrays
        X, y = self.prepare_arrays()
        
        # Compute statistics
        stats = self.compute_statistics(X, y)
        
        # Save arrays
        np.save(os.path.join(output_dir, 'X.npy'), X)
        np.save(os.path.join(output_dir, 'y.npy'), y)
        
        # Save statistics
        with open(os.path.join(output_dir, 'stats.pkl'), 'wb') as f:
            pickle.dump(stats, f)
        
        # Save raw samples for reference
        with open(os.path.join(output_dir, 'samples.json'), 'w') as f:
            json.dump(self.samples, f, indent=2)
        
        print(f"\nDataset saved to {output_dir}/")
        print(f"  - X.npy: Input features")
        print(f"  - y.npy: Output coordinates")
        print(f"  - stats.pkl: Normalization statistics")
        print(f"  - samples.json: Raw samples")


def main():
    """
    Main function to prepare dataset
    """
    # MODIFY THIS: Add paths to your data folders
    # Each folder should contain coords.json and door2/ subfolder with detections
    data_folders = [
        # Example:
        '/Users/ng/Downloads/coord_data/camera_door2_2025-11-27_10-00-22',
        '/Users/ng/Downloads/coord_data/camera_door2_2025-11-27_15-08-08',
        '/Users/ng/Downloads/coord_data/camera_door2_2025-11-27_17-12-55',
        '/Users/ng/Downloads/coord_data/camera_door2_2025-12-19_09-05-08',
        '/Users/ng/Downloads/coord_data/camera_door2_2025-12-19_09-42-44',
        
        # '/path/to/another_folder',
        # Add more folders here...
    ]
    
    # If you have a parent directory containing multiple folders
    # You can uncomment this to auto-detect:
    """
    parent_dir = '/path/to/parent/directory'
    if os.path.exists(parent_dir):
        data_folders = [
            os.path.join(parent_dir, d) 
            for d in os.listdir(parent_dir) 
            if os.path.isdir(os.path.join(parent_dir, d))
        ]
    """
    
    if len(data_folders) == 0:
        print("ERROR: No data folders specified!")
        print("Please edit the 'data_folders' list in the main() function")
        print("to include paths to your data folders.")
        return
    
    # Build dataset
    builder = CoordinateDatasetBuilder(data_folders)
    builder.build_dataset()
    
    # Save dataset
    if len(builder.samples) > 0:
        builder.save_dataset(output_dir='./dataset')
        print("\n✓ Data preparation complete!")
    else:
        print("\n✗ No samples found. Please check your folder paths.")


if __name__ == '__main__':
    main()