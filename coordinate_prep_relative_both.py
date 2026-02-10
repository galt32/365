"""
Data Preparation Script for Coordinate Mapping Model
Converts coordinate pairs with fridge bbox context
ENHANCED: Handles coords_top.json and coords_bottom.json separately
         Parses server paths to extract folder and filename only
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import pickle
from PIL import Image


class CoordinateDatasetBuilder:
    def __init__(self, root_folders: List[str], coord_file_name: str, view_name: str):
        """
        Initialize dataset builder
        
        Args:
            root_folders: List of paths to folders containing coord JSON files
            coord_file_name: Name of the coordinate file (e.g., 'coords_top.json' or 'coords_bottom.json')
            view_name: Name of the secondary view ('top' or 'bottom')
        """
        self.root_folders = root_folders
        self.coord_file_name = coord_file_name
        self.view_name = view_name  # 'top' or 'bottom'
        self.samples = []
        
    def parse_server_path(self, server_path: str) -> Tuple[str, str]:
        """
        Parse server path to extract folder name and filename
        
        Example:
            Input: "/tmp/labeling_duo_coord_uploads/.../folder1/door2/frame_000163.jpg"
            Output: ("door2", "frame_000163.jpg")
        
        Args:
            server_path: Full server path
            
        Returns:
            Tuple of (folder_name, filename)
        """
        # Split path and get last two parts
        parts = server_path.split('/')
        filename = parts[-1]  # Last part is filename
        folder_name = parts[-2]  # Second to last is folder (door2, top, bottom)
        
        return folder_name, filename
    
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
        Process a single folder containing coordinate JSON
        
        Args:
            folder_path: Path to folder
        """
        coords_file = os.path.join(folder_path, self.coord_file_name)
        
        if not os.path.exists(coords_file):
            print(f"{self.coord_file_name} not found in {folder_path}")
            return
        
        # Load coords JSON file
        with open(coords_file, 'r') as f:
            coords_data = json.load(f)
        
        # Process each entry
        for entry in coords_data:
            server_file1_path = entry['file1_path']  # door2 image path (server path)
            server_file2_path = entry['file2_path']  # top/bottom image path (server path)
            
            # Parse server paths to get folder and filename
            folder1, filename1 = self.parse_server_path(server_file1_path)
            folder2, filename2 = self.parse_server_path(server_file2_path)
            
            # Construct local paths
            door2_local_path = os.path.join(folder_path, folder1, filename1)
            view_local_path = os.path.join(folder_path, folder2, filename2)
            
            # Verify folders match expected pattern
            if folder1 != 'door2':
                print(f"Warning: Expected folder1 to be 'door2', got '{folder1}'")
                continue
            
            if folder2 != self.view_name:
                print(f"Warning: Expected folder2 to be '{self.view_name}', got '{folder2}'")
                continue
            
            # Get image dimensions
            door2_width, door2_height = self.get_image_dimensions(door2_local_path)
            view_width, view_height = self.get_image_dimensions(view_local_path)
            
            # Extract frame name from door2 filename
            frame_name = Path(filename1).stem  # e.g., "frame_000206"
            
            # Construct detection file path
            detection_file = os.path.join(folder_path, 'door2', f"{frame_name}_detections.json")
            
            # Get fridge bbox
            fridge_bbox = self.extract_fridge_bbox(detection_file)
            
            # Process each coordinate pair
            image1_coords = entry['image1_coordinates']  # door2 coords
            image2_coords = entry['image2_coordinates']  # top/bottom coords
            
            # Match coordinates by number
            for coord1 in image1_coords:
                # Find matching coordinate in secondary view
                coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                
                if coord2 is not None:
                    # Normalize coordinates to [0, 1] range
                    # Secondary view coordinates (top or bottom)
                    view_x_norm = coord2['x'] / view_width
                    view_y_norm = coord2['y'] / view_height
                    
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
                        # Input: normalized view coordinates + normalized fridge bbox features
                        f'{self.view_name}_x': view_x_norm,
                        f'{self.view_name}_y': view_y_norm,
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
                        f'{self.view_name}_width': view_width,
                        f'{self.view_name}_height': view_height,
                        
                        # Metadata
                        'frame_name': frame_name,
                        'point_number': coord1['number'],
                        'view_type': self.view_name
                    }
                    
                    self.samples.append(sample)
    
    def build_dataset(self):
        """
        Build dataset from all folders
        """
        print(f"Processing {len(self.root_folders)} folders for {self.view_name} view...")
        
        for folder in self.root_folders:
            if os.path.exists(folder):
                print(f"Processing: {folder}")
                self.process_folder(folder)
            else:
                print(f"Folder not found: {folder}")
        
        print(f"\nTotal samples collected for {self.view_name}: {len(self.samples)}")
    
    def prepare_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert samples to numpy arrays for training
        
        Returns:
            X: Input features (N, 10) - [view_x_norm, view_y_norm, bbox features...]
            y: Output coordinates (N, 2) - [door2_x_norm, door2_y_norm]
        """
        if len(self.samples) == 0:
            raise ValueError("No samples found. Run build_dataset() first.")
        
        # Feature selection - all normalized coordinates
        X = []
        y = []
        
        for sample in self.samples:
            # Input features: normalized view coords + normalized fridge bbox
            features = [
                sample[f'{self.view_name}_x'],
                sample[f'{self.view_name}_y'],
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
        
        print(f"\nDataset shape for {self.view_name}:")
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
        stats = {
            'X_mean': X.mean(axis=0),
            'X_std': X.std(axis=0) + 1e-8,  # Add small epsilon to avoid division by zero
            'y_mean': y.mean(axis=0),
            'y_std': y.std(axis=0) + 1e-8,
            
            # Store typical image dimensions for reference
            'door2_width': int(np.median([s['door2_width'] for s in self.samples])),
            'door2_height': int(np.median([s['door2_height'] for s in self.samples])),
            f'{self.view_name}_width': int(np.median([s[f'{self.view_name}_width'] for s in self.samples])),
            f'{self.view_name}_height': int(np.median([s[f'{self.view_name}_height'] for s in self.samples])),
            
            # Flag to indicate coordinates are normalized
            'coordinates_normalized': True,
            'view_type': self.view_name
        }
        
        print(f"\nNormalization Statistics for {self.view_name}:")
        print(f"  X mean: {stats['X_mean']}")
        print(f"  X std: {stats['X_std']}")
        print(f"  y mean: {stats['y_mean']}")
        print(f"  y std: {stats['y_std']}")
        print(f"\nTypical Image Dimensions:")
        print(f"  Door2: {stats['door2_width']} x {stats['door2_height']}")
        print(f"  {self.view_name.title()}: {stats[f'{self.view_name}_width']} x {stats[f'{self.view_name}_height']}")
        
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


def discover_data_folders(parent_dir: str) -> List[str]:
    """
    Discover all subfolders in parent directory that contain coordinate data
    
    Args:
        parent_dir: Path to parent directory containing data folders
        
    Returns:
        List of valid data folder paths
    """
    if not os.path.exists(parent_dir):
        print(f"ERROR: Parent directory not found: {parent_dir}")
        return []
    
    if not os.path.isdir(parent_dir):
        print(f"ERROR: Path is not a directory: {parent_dir}")
        return []
    
    data_folders = []
    
    # List all items in parent directory
    try:
        items = os.listdir(parent_dir)
    except Exception as e:
        print(f"ERROR: Cannot read directory {parent_dir}: {e}")
        return []
    
    # Check each item
    for item in items:
        item_path = os.path.join(parent_dir, item)
        
        # Skip if not a directory
        if not os.path.isdir(item_path):
            continue
        
        # Check if this folder has any of the required files or folders
        has_coords_top = os.path.exists(os.path.join(item_path, 'coords_top.json'))
        has_coords_bottom = os.path.exists(os.path.join(item_path, 'coords_bottom.json'))
        has_door2 = os.path.isdir(os.path.join(item_path, 'door2'))
        
        # If it has at least one coords file and door2 folder, it's valid
        if (has_coords_top or has_coords_bottom) and has_door2:
            data_folders.append(item_path)
    
    return sorted(data_folders)


def main():
    """
    Main function to prepare datasets
    """
    # MODIFY THIS: Set path to your parent directory containing all data folders
    # The script will automatically discover and process all subfolders
    parent_directory = '/Users/ng/Downloads/coords7 2/coords7/coord_data/'
    
    # Alternative: You can also specify multiple parent directories
    # parent_directories = [
    #     '/Users/ng/Downloads/coords7/coord_data',
    #     '/Users/ng/Downloads/coord_data',
    # ]
    
    if not os.path.exists(parent_directory):
        print("ERROR: Parent directory not found!")
        print(f"Please set the 'parent_directory' variable to your data folder path")
        print(f"Current path: {parent_directory}")
        return
    
    # Discover all data folders
    print("="*70)
    print("DISCOVERING DATA FOLDERS")
    print("="*70)
    print(f"Scanning: {parent_directory}")
    print()
    
    data_folders = discover_data_folders(parent_directory)
    
    # If you want to use multiple parent directories, uncomment this:
    # data_folders = []
    # for parent_dir in parent_directories:
    #     data_folders.extend(discover_data_folders(parent_dir))
    
    if len(data_folders) == 0:
        print("ERROR: No valid data folders found!")
        print("\nEach folder should contain:")
        print("  - coords_top.json and/or coords_bottom.json")
        print("  - door2/ subfolder")
        print("  - top/ and/or bottom/ subfolders")
        return
    
    print(f"Found {len(data_folders)} valid data folders:")
    for i, folder in enumerate(data_folders, 1):
        folder_name = os.path.basename(folder)
        has_top = "✓" if os.path.exists(os.path.join(folder, 'coords_top.json')) else "✗"
        has_bottom = "✓" if os.path.exists(os.path.join(folder, 'coords_bottom.json')) else "✗"
        print(f"  {i}. {folder_name}")
        print(f"      coords_top.json: {has_top}  |  coords_bottom.json: {has_bottom}")
    
    print("\n" + "="*70)
    print("DUAL DATASET PREPARATION")
    print("="*70)
    
    # Build door2 ↔ top dataset
    print("\n" + "="*70)
    print("BUILDING DOOR2 ↔ TOP DATASET")
    print("="*70)
    builder_top = CoordinateDatasetBuilder(
        root_folders=data_folders,
        coord_file_name='coords_top.json',
        view_name='top'
    )
    builder_top.build_dataset()
    
    if len(builder_top.samples) > 0:
        builder_top.save_dataset(output_dir='./dataset_door2_top')
        print("\n✓ Door2-Top dataset preparation complete!")
    else:
        print("\n✗ No samples found for door2-top dataset.")
    
    # Build door2 ↔ bottom dataset
    print("\n" + "="*70)
    print("BUILDING DOOR2 ↔ BOTTOM DATASET")
    print("="*70)
    builder_bottom = CoordinateDatasetBuilder(
        root_folders=data_folders,
        coord_file_name='coords_bottom.json',
        view_name='bottom'
    )
    builder_bottom.build_dataset()
    
    if len(builder_bottom.samples) > 0:
        builder_bottom.save_dataset(output_dir='./dataset_door2_bottom')
        print("\n✓ Door2-Bottom dataset preparation complete!")
    else:
        print("\n✗ No samples found for door2-bottom dataset.")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Door2-Top samples: {len(builder_top.samples)}")
    print(f"Door2-Bottom samples: {len(builder_bottom.samples)}")
    print(f"Total samples: {len(builder_top.samples) + len(builder_bottom.samples)}")
    print("\n📊 All coordinates are normalized to [0, 1] range relative to image dimensions")
    print("   This makes the model resolution-independent and improves training stability")
    print("\n📁 Output directories:")
    print("   - ./dataset_door2_top/")
    print("   - ./dataset_door2_bottom/")


if __name__ == '__main__':
    main()