"""
Data Preparation Script for Coordinate Mapping Model
Converts coordinate pairs from top view to door2 view with fridge bbox context
ENHANCED: Normalizes all coordinates relative to image dimensions
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import pickle
from PIL import Image


class CoordinateDatasetBuilder:
    def __init__(self, root_folders: List[str]):
        """
        Initialize dataset builder
        
        Args:
            root_folders: List of paths to folders containing coords.json and door2 detections
        """
        self.root_folders = root_folders
        self.samples = []
        
    def get_image_dimensions(self, image_path: str) -> Tuple[int, int]:
        """
        Get image dimensions from image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (width, height)
        """
        try:
            with Image.open(image_path) as img:
                return img.size  # Returns (width, height)
        except Exception as e:
            print(f"Error reading image {image_path}: {e}")
            return (1920, 1080)  # Default dimensions
    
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
            
            # Get image dimensions
            door2_full_path = os.path.join(folder_path, file1_path)
            top_full_path = os.path.join(folder_path, file2_path)
            
            door2_width, door2_height = self.get_image_dimensions(door2_full_path)
            top_width, top_height = self.get_image_dimensions(top_full_path)
            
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
                    # Normalize coordinates to [0, 1] range
                    # Top view coordinates
                    top_x_norm = coord2['x'] / top_width
                    top_y_norm = coord2['y'] / top_height
                    
                    # Door2 view coordinates
                    door2_x_norm = coord1['x'] / door2_width
                    door2_y_norm = coord1['y'] / door2_height
                    
                    # Fridge bbox normalized to door2 image dimensions
                    fridge_x1_norm = fridge_bbox['x1'] / door2_width
                    fridge_y1_norm = fridge_bbox['y1'] / door2_height
                    fridge_x2_norm = fridge_bbox['x2'] / door2_width
                    fridge_y2_norm = fridge_bbox['y2'] / door2_height
                    fridge_width_norm = fridge_bbox['width'] / door2_width
                    fridge_height_norm = fridge_bbox['height'] / door2_height
                    fridge_center_x_norm = fridge_bbox['center_x'] / door2_width
                    fridge_center_y_norm = fridge_bbox['center_y'] / door2_height
                    
                    # Create training sample
                    sample = {
                        # Input: normalized top view coordinates + normalized fridge bbox features
                        'top_x': top_x_norm,
                        'top_y': top_y_norm,
                        'fridge_x1': fridge_x1_norm,
                        'fridge_y1': fridge_y1_norm,
                        'fridge_x2': fridge_x2_norm,
                        'fridge_y2': fridge_y2_norm,
                        'fridge_width': fridge_width_norm,
                        'fridge_height': fridge_height_norm,
                        'fridge_center_x': fridge_center_x_norm,
                        'fridge_center_y': fridge_center_y_norm,
                        
                        # Output: normalized door2 view coordinates
                        'door2_x': door2_x_norm,
                        'door2_y': door2_y_norm,
                        
                        # Image dimensions for denormalization
                        'door2_width': door2_width,
                        'door2_height': door2_height,
                        'top_width': top_width,
                        'top_height': top_height,
                        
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
            X: Input features (N, 10) - [top_x_norm, top_y_norm, bbox features...]
            y: Output coordinates (N, 2) - [door2_x_norm, door2_y_norm]
        """
        if len(self.samples) == 0:
            raise ValueError("No samples found. Run build_dataset() first.")
        
        # Feature selection - all normalized coordinates
        X = []
        y = []
        
        for sample in self.samples:
            # Input features: normalized top coords + normalized fridge bbox
            # Using all 10 features for better context
            features = [
                sample['top_x'],
                sample['top_y'],
                sample['fridge_x1'],
                sample['fridge_y1'],
                sample['fridge_x2'],
                sample['fridge_y2'],
                sample['fridge_width'],
                sample['fridge_height'],
                sample['fridge_center_x'],
                sample['fridge_center_y']
            ]
            
            # Output: normalized door2 coordinates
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
        print(f"\nCoordinate ranges (should be mostly in [0, 1]):")
        print(f"  X min: {X.min(axis=0)}")
        print(f"  X max: {X.max(axis=0)}")
        print(f"  y min: {y.min(axis=0)}")
        print(f"  y max: {y.max(axis=0)}")
        
        return X, y
    
    def compute_statistics(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Compute normalization statistics
        
        Args:
            X: Input features (already normalized to image dimensions)
            y: Output targets (already normalized to image dimensions)
            
        Returns:
            Dictionary with mean and std for inputs and outputs, plus image dimensions
        """
        # Since coordinates are already normalized, we can optionally apply
        # further standardization if needed, but it's not strictly necessary
        # For normalized coordinates [0,1], mean should be ~0.5, std ~0.2-0.3
        
        stats = {
            'X_mean': X.mean(axis=0),
            'X_std': X.std(axis=0) + 1e-8,  # Add small epsilon to avoid division by zero
            'y_mean': y.mean(axis=0),
            'y_std': y.std(axis=0) + 1e-8,
            
            # Store typical image dimensions for reference
            'door2_width': int(np.median([s['door2_width'] for s in self.samples])),
            'door2_height': int(np.median([s['door2_height'] for s in self.samples])),
            'top_width': int(np.median([s['top_width'] for s in self.samples])),
            'top_height': int(np.median([s['top_height'] for s in self.samples])),
            
            # Flag to indicate coordinates are normalized
            'coordinates_normalized': True
        }
        
        print("\nNormalization Statistics:")
        print(f"  X mean: {stats['X_mean']}")
        print(f"  X std: {stats['X_std']}")
        print(f"  y mean: {stats['y_mean']}")
        print(f"  y std: {stats['y_std']}")
        print(f"\nTypical Image Dimensions:")
        print(f"  Door2: {stats['door2_width']} x {stats['door2_height']}")
        print(f"  Top: {stats['top_width']} x {stats['top_height']}")
        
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
        print(f"  - X.npy: Normalized input features")
        print(f"  - y.npy: Normalized output coordinates")
        print(f"  - stats.pkl: Normalization statistics & image dimensions")
        print(f"  - samples.json: Raw samples with metadata")
        
        # Print denormalization example
        print(f"\n📝 To denormalize predictions:")
        print(f"   door2_x_pixels = prediction[0] * {stats['door2_width']}")
        print(f"   door2_y_pixels = prediction[1] * {stats['door2_height']}")


def main():
    """
    Main function to prepare dataset
    """
    # MODIFY THIS: Add paths to your data folders
    # Each folder should contain coords.json and door2/ subfolder with detections
    data_folders = [
        # Example:
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_10-06-04',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_10-05-25',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_10-04-55',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_10-04-08',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_10-01-17',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_09-59-14',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_09-54-24',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_09-53-46',
        '/Users/ng/Downloads/coords7/coord_data/camera_door2_2025-12-19_09-53-06',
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
        print("\n📊 All coordinates are normalized to [0, 1] range relative to image dimensions")
        print("   This makes the model resolution-independent and improves training stability")
    else:
        print("\n✗ No samples found. Please check your folder paths.")


if __name__ == '__main__':
    main()