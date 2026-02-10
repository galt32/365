#!/usr/bin/env python3
"""
=============================================================================
ONNX COORDINATE TRANSFORM - INFERENCE & VISUALIZATION (6 FEATURES)
=============================================================================
Loads trained ONNX model and visualizes predictions vs ground truth
on actual door2 and top/bottom view images.

ENHANCED: 
- Uses 6 features: [view_x, view_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]
- Supports both top and bottom views with auto-discovery
- Processes both views in a single run

Author: Claude
Date: 2025
=============================================================================
"""

import numpy as np
import pickle
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
import warnings

warnings.filterwarnings('ignore')

try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: ONNX Runtime required. Install: pip install onnxruntime")
    exit(1)

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("ERROR: matplotlib required. Install: pip install matplotlib")
    exit(1)

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("ERROR: PIL required. Install: pip install pillow")
    exit(1)

import joblib


# ============================================================================
# CONFIGURATION - EDIT THESE PATHS
# ============================================================================

# Process both views (set to True to process both, or set specific view below)
PROCESS_BOTH_VIEWS = True  # Set to False to process single view only

# If PROCESS_BOTH_VIEWS is False, choose view type: 'top' or 'bottom'
SINGLE_VIEW_TYPE = 'bottom'

# Paths to your trained ONNX models and scalers
MODEL_PATH_TOP = './models_onnx_top/coord_transform.onnx'
SCALER_PATH_TOP = './models_onnx_top/scaler.pkl'
STATS_PATH_TOP = './dataset_door2_top/stats.pkl'

MODEL_PATH_BOTTOM = './models_onnx_bottom/coord_transform.onnx'
SCALER_PATH_BOTTOM = './models_onnx_bottom/scaler.pkl'
STATS_PATH_BOTTOM = './dataset_door2_bottom/stats.pkl'

# Parent directory containing all data folders (auto-discovery)
PARENT_DIRECTORY = '/Users/ng/Downloads/coords7 2/coords7/coord_data/'

# Alternative: Use multiple parent directories (uncomment to use)
# PARENT_DIRECTORIES = [
#     '/Users/ng/Downloads/coords7/coord_data',
#     '/Users/ng/Downloads/coord_data',
# ]

# Output directory for visualizations
OUTPUT_DIR_BASE = './predictions_visualization'

# Number of samples to visualize per view (set to None to visualize all)
NUM_SAMPLES_TO_VISUALIZE = 20


# ============================================================================
# FOLDER DISCOVERY
# ============================================================================

def discover_data_folders(parent_dir: str, view_type: str) -> List[str]:
    """
    Discover all subfolders in parent directory that contain coordinate data
    
    Args:
        parent_dir: Path to parent directory containing data folders
        view_type: 'top' or 'bottom'
        
    Returns:
        List of valid data folder paths
    """
    if not os.path.exists(parent_dir):
        print(f"ERROR: Parent directory not found: {parent_dir}")
        return []
    
    if not os.path.isdir(parent_dir):
        print(f"ERROR: Path is not a directory: {parent_dir}")
        return []
    
    coord_file = f'coords_{view_type}.json'
    data_folders = []
    
    try:
        items = os.listdir(parent_dir)
    except Exception as e:
        print(f"ERROR: Cannot read directory {parent_dir}: {e}")
        return []
    
    for item in items:
        item_path = os.path.join(parent_dir, item)
        
        if not os.path.isdir(item_path):
            continue
        
        has_coords = os.path.exists(os.path.join(item_path, coord_file))
        has_door2 = os.path.isdir(os.path.join(item_path, 'door2'))
        has_view = os.path.isdir(os.path.join(item_path, view_type))
        
        if has_coords and has_door2 and has_view:
            data_folders.append(item_path)
    
    return sorted(data_folders)


# ============================================================================
# ONNX INFERENCE
# ============================================================================

class ONNXCoordTransform:
    """ONNX Runtime inference for coordinate transformation (6 features)"""
    
    def __init__(self, onnx_path: str, scaler_path: str, stats_path: str, view_type: str):
        self.session = ort.InferenceSession(onnx_path)
        self.scaler = joblib.load(scaler_path)
        self.view_type = view_type
        
        with open(stats_path, 'rb') as f:
            self.stats = pickle.load(f)
        
        self.door2_w = self.stats.get('door2_width', 1920)
        self.door2_h = self.stats.get('door2_height', 1080)
        self.view_w = self.stats.get(f'{view_type}_width', 1920)
        self.view_h = self.stats.get(f'{view_type}_height', 1080)
        
        print(f"✓ ONNX model loaded: {onnx_path}")
        print(f"  View type: {view_type}")
        print(f"  Features: 6 (view_x, view_y, center_x, center_y, width, height)")
        print(f"  Door2 dimensions: {self.door2_w}x{self.door2_h}")
        print(f"  {view_type.title()} dimensions: {self.view_w}x{self.view_h}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ONNX model"""
        X_s = self.scaler.transform(X)
        X_f = X_s.astype(np.float32)
        
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name
        
        result = self.session.run([output_name], {input_name: X_f})
        
        return result[0]


# ============================================================================
# DATA LOADER
# ============================================================================

class DataLoader:
    """Load data from folders and prepare for inference (6 features)"""
    
    def __init__(self, folders: List[str], view_type: str):
        self.folders = folders
        self.view_type = view_type
        self.coord_file = f'coords_{view_type}.json'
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
        parts = server_path.split('/')
        filename = parts[-1]
        folder_name = parts[-2]
        
        return folder_name, filename
    
    def get_image_dimensions(self, image_path: str) -> Tuple[int, int]:
        """Get image dimensions"""
        try:
            with Image.open(image_path) as img:
                return img.size
        except Exception as e:
            print(f"Error reading image {image_path}: {e}")
            return (1920, 1080)
    
    def extract_fridge_bbox(self, detection_path: str) -> Dict[str, float]:
        """Extract fridge bounding box from detection JSON"""
        try:
            with open(detection_path, 'r') as f:
                data = json.load(f)
            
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
        
        return {
            'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0,
            'width': 0, 'height': 0, 'center_x': 0, 'center_y': 0
        }
    
    def load_all_data(self):
        """Load all data from folders and create 6 features"""
        print("\n" + "=" * 70)
        print(f"LOADING DATA FROM FOLDERS ({self.view_type.upper()} VIEW)")
        print("=" * 70)
        
        for folder in self.folders:
            if not os.path.exists(folder):
                print(f"Folder not found: {folder}")
                continue
            
            coords_file = os.path.join(folder, self.coord_file)
            if not os.path.exists(coords_file):
                print(f"{self.coord_file} not found in {folder}")
                continue
            
            print(f"Processing: {os.path.basename(folder)}")
            
            with open(coords_file, 'r') as f:
                coords_data = json.load(f)
            
            for entry in coords_data:
                server_file1_path = entry['file1_path']  # door2 (server path)
                server_file2_path = entry['file2_path']  # top/bottom (server path)
                
                # Parse server paths
                folder1, filename1 = self.parse_server_path(server_file1_path)
                folder2, filename2 = self.parse_server_path(server_file2_path)
                
                # Verify folders match expected pattern
                if folder1 != 'door2' or folder2 != self.view_type:
                    continue
                
                # Construct local paths
                door2_full_path = os.path.join(folder, folder1, filename1)
                view_full_path = os.path.join(folder, folder2, filename2)
                
                if not os.path.exists(door2_full_path) or not os.path.exists(view_full_path):
                    continue
                
                door2_width, door2_height = self.get_image_dimensions(door2_full_path)
                view_width, view_height = self.get_image_dimensions(view_full_path)
                
                frame_name = Path(filename1).stem
                detection_file = os.path.join(folder, 'door2', f"{frame_name}_detections.json")
                
                fridge_bbox = self.extract_fridge_bbox(detection_file)
                
                image1_coords = entry['image1_coordinates']  # door2 coords
                image2_coords = entry['image2_coordinates']  # view coords
                
                for coord1 in image1_coords:
                    coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                    
                    if coord2 is not None:
                        # Create 6 features to match training
                        # Features: [view_x, view_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]
                        features = np.array([
                            coord2['x'] / view_width,                    # view_x
                            coord2['y'] / view_height,                   # view_y
                            fridge_bbox['center_x'] / door2_width,       # fridge_center_x
                            fridge_bbox['center_y'] / door2_height,      # fridge_center_y
                            fridge_bbox['width'] / door2_width,          # fridge_width
                            fridge_bbox['height'] / door2_height         # fridge_height
                        ], dtype=np.float32)
                        
                        # Ground truth
                        gt = np.array([
                            coord1['x'] / door2_width,
                            coord1['y'] / door2_height
                        ], dtype=np.float32)
                        
                        sample = {
                            'features': features,
                            'gt_normalized': gt,
                            'gt_pixels': np.array([coord1['x'], coord1['y']]),
                            'view_pixels': np.array([coord2['x'], coord2['y']]),
                            'fridge_bbox': fridge_bbox,
                            'door2_path': door2_full_path,
                            'view_path': view_full_path,
                            'door2_dims': (door2_width, door2_height),
                            'view_dims': (view_width, view_height),
                            'frame_name': frame_name,
                            'point_number': coord1['number']
                        }
                        
                        self.samples.append(sample)
        
        print(f"\nTotal samples loaded: {len(self.samples)}")
        return self.samples


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_predictions(samples: List[Dict], predictions: np.ndarray, output_dir: str, view_type: str):
    """Visualize predictions vs ground truth on actual images"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print(f"GENERATING VISUALIZATIONS ({view_type.upper()} VIEW)")
    print("=" * 70)
    
    # Calculate errors
    errors_px = []
    for i, sample in enumerate(samples):
        pred_px = predictions[i] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
        gt_px = sample['gt_pixels']
        error = np.linalg.norm(pred_px - gt_px)
        errors_px.append(error)
    
    errors_px = np.array(errors_px)
    
    print(f"Prediction Errors:")
    print(f"  Mean: {errors_px.mean():.2f} px")
    print(f"  Std: {errors_px.std():.2f} px")
    print(f"  Median: {np.median(errors_px):.2f} px")
    print(f"  90th percentile: {np.percentile(errors_px, 90):.2f} px")
    print(f"  Max: {errors_px.max():.2f} px")
    
    # Group samples by image
    image_groups = {}
    for i, sample in enumerate(samples):
        key = sample['door2_path']
        if key not in image_groups:
            image_groups[key] = []
        image_groups[key].append((i, sample))
    
    print(f"\nGenerating visualizations for {len(image_groups)} unique images...")
    
    # Visualize each image
    for img_idx, (door2_path, sample_list) in enumerate(image_groups.items()):
        if img_idx >= NUM_SAMPLES_TO_VISUALIZE and NUM_SAMPLES_TO_VISUALIZE is not None:
            break
        
        # Load images
        try:
            door2_img = Image.open(door2_path).convert('RGB')
            view_img = Image.open(sample_list[0][1]['view_path']).convert('RGB')
        except Exception as e:
            print(f"Error loading images: {e}")
            continue
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Door2 view with predictions and GT
        ax_door2 = axes[0]
        ax_door2.imshow(door2_img)
        
        # Draw fridge bbox
        fridge_bbox = sample_list[0][1]['fridge_bbox']
        rect = mpatches.Rectangle(
            (fridge_bbox['x1'], fridge_bbox['y1']),
            fridge_bbox['width'], fridge_bbox['height'],
            linewidth=3, edgecolor='yellow', facecolor='none',
            linestyle='--', label='Fridge BBox'
        )
        ax_door2.add_patch(rect)
        
        # Plot all points for this image
        total_error = 0
        for sample_idx, sample in sample_list:
            pred_px = predictions[sample_idx] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
            gt_px = sample['gt_pixels']
            point_num = sample['point_number']
            error = errors_px[sample_idx]
            total_error += error
            
            # Ground truth (green)
            ax_door2.plot(gt_px[0], gt_px[1], 'go', markersize=15, 
                         markeredgewidth=2, markeredgecolor='white', 
                         label='GT' if sample_idx == sample_list[0][0] else '')
            
            # Prediction (red)
            ax_door2.plot(pred_px[0], pred_px[1], 'rx', markersize=15, 
                         markeredgewidth=3, 
                         label='Predicted' if sample_idx == sample_list[0][0] else '')
            
            # Arrow from GT to Prediction
            ax_door2.arrow(gt_px[0], gt_px[1], 
                          pred_px[0] - gt_px[0], pred_px[1] - gt_px[1],
                          head_width=20, head_length=30, fc='orange', ec='orange',
                          alpha=0.6, linewidth=2)
            
            # Label with point number and error
            ax_door2.text(gt_px[0], gt_px[1] - 30, f'#{point_num}\n{error:.1f}px',
                         fontsize=10, color='white', fontweight='bold',
                         ha='center', va='bottom',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        avg_error = total_error / len(sample_list)
        ax_door2.set_title(f'Door2 View - Predictions vs GT\nAvg Error: {avg_error:.2f} px', 
                          fontsize=14, fontweight='bold')
        ax_door2.legend(loc='upper right', fontsize=12)
        ax_door2.axis('off')
        
        # View (top/bottom) with GT points
        ax_view = axes[1]
        ax_view.imshow(view_img)
        
        for sample_idx, sample in sample_list:
            view_px = sample['view_pixels']
            point_num = sample['point_number']
            
            # View coordinates (blue)
            ax_view.plot(view_px[0], view_px[1], 'bo', markersize=15,
                       markeredgewidth=2, markeredgecolor='white')
            
            ax_view.text(view_px[0], view_px[1] - 30, f'#{point_num}',
                       fontsize=10, color='white', fontweight='bold',
                       ha='center', va='bottom',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.7))
        
        ax_view.set_title(f'{view_type.title()} View - Input Points', fontsize=14, fontweight='bold')
        ax_view.axis('off')
        
        # Save
        frame_name = sample_list[0][1]['frame_name']
        output_path = os.path.join(output_dir, f'{frame_name}_prediction.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved: {os.path.basename(output_path)} (Avg error: {avg_error:.2f} px)")
    
    # Create summary plot
    create_summary_plot(samples, predictions, errors_px, output_dir, view_type)


def create_summary_plot(samples: List[Dict], predictions: np.ndarray, errors_px: np.ndarray, output_dir: str, view_type: str):
    """Create summary statistics plot"""
    
    print("\nCreating summary plot...")
    
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Error distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(errors_px, bins=50, color='#3498DB', edgecolor='black', alpha=0.7)
    ax1.axvline(errors_px.mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {errors_px.mean():.2f} px')
    ax1.axvline(np.median(errors_px), color='green', linestyle='--', linewidth=2,
                label=f'Median: {np.median(errors_px):.2f} px')
    ax1.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Prediction Error Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3, axis='y')
    
    # 2. Cumulative error
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_errors = np.sort(errors_px)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
    ax2.plot(sorted_errors, cumulative, linewidth=2.5, color='#2ECC71')
    ax2.axvline(np.percentile(errors_px, 50), color='orange', linestyle='--',
                linewidth=2, label=f'50%: {np.percentile(errors_px, 50):.2f} px')
    ax2.axvline(np.percentile(errors_px, 90), color='red', linestyle='--',
                linewidth=2, label=f'90%: {np.percentile(errors_px, 90):.2f} px')
    ax2.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Percentage (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, np.percentile(errors_px, 98))
    
    # 3. X coordinate accuracy
    ax3 = fig.add_subplot(gs[0, 2])
    gt_x = np.array([s['gt_pixels'][0] for s in samples])
    pred_x = np.array([predictions[i][0] * s['door2_dims'][0] for i, s in enumerate(samples)])
    ax3.scatter(gt_x, pred_x, alpha=0.5, s=30, c=errors_px, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(errors_px, 95), edgecolors='black', linewidth=0.3)
    max_x = max(gt_x.max(), pred_x.max())
    ax3.plot([0, max_x], [0, max_x], 'r--', linewidth=2, label='Perfect')
    ax3.set_xlabel('Ground Truth X (px)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Predicted X (px)', fontsize=12, fontweight='bold')
    ax3.set_title('X Coordinate Prediction', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(alpha=0.3)
    ax3.set_aspect('equal', adjustable='box')
    
    # 4. Y coordinate accuracy
    ax4 = fig.add_subplot(gs[1, 0])
    gt_y = np.array([s['gt_pixels'][1] for s in samples])
    pred_y = np.array([predictions[i][1] * s['door2_dims'][1] for i, s in enumerate(samples)])
    ax4.scatter(gt_y, pred_y, alpha=0.5, s=30, c=errors_px, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(errors_px, 95), edgecolors='black', linewidth=0.3)
    max_y = max(gt_y.max(), pred_y.max())
    ax4.plot([0, max_y], [0, max_y], 'r--', linewidth=2, label='Perfect')
    ax4.set_xlabel('Ground Truth Y (px)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted Y (px)', fontsize=12, fontweight='bold')
    ax4.set_title('Y Coordinate Prediction', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(alpha=0.3)
    ax4.set_aspect('equal', adjustable='box')
    
    # 5. Error by point number
    ax5 = fig.add_subplot(gs[1, 1])
    point_numbers = [s['point_number'] for s in samples]
    unique_points = sorted(set(point_numbers))
    point_errors = [errors_px[[i for i, s in enumerate(samples) if s['point_number'] == p]].mean() 
                    for p in unique_points]
    ax5.bar(unique_points, point_errors, color='#E74C3C', edgecolor='black', alpha=0.7)
    ax5.set_xlabel('Point Number', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Average Error (px)', fontsize=12, fontweight='bold')
    ax5.set_title('Error by Point Number', fontsize=14, fontweight='bold')
    ax5.grid(alpha=0.3, axis='y')
    
    # 6. Statistics summary
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary_text = f"""
╔═══════════════════════════════════════╗
║      PREDICTION PERFORMANCE           ║
║      View: {view_type.upper():^28s} ║
║      Features: 6                      ║
╚═══════════════════════════════════════╝

📊 DATASET
   • Total Samples: {len(samples)}
   • Unique Images: {len(set(s['door2_path'] for s in samples))}

🎯 PIXEL ERRORS
   • Mean: {errors_px.mean():.2f} ± {errors_px.std():.2f} px
   • Median: {np.median(errors_px):.2f} px
   • Min: {errors_px.min():.2f} px
   • Max: {errors_px.max():.2f} px
   
📈 PERCENTILES
   • 50th: {np.percentile(errors_px, 50):.2f} px
   • 75th: {np.percentile(errors_px, 75):.2f} px
   • 90th: {np.percentile(errors_px, 90):.2f} px
   • 95th: {np.percentile(errors_px, 95):.2f} px

🖼️  IMAGE INFO
   • Door2: {samples[0]['door2_dims'][0]} x {samples[0]['door2_dims'][1]} px
   • {view_type.title()}: {samples[0]['view_dims'][0]} x {samples[0]['view_dims'][1]} px
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0', 
                      alpha=0.8, edgecolor='#333333', linewidth=2))
    
    fig.suptitle(f'Coordinate Transformation - Prediction Summary ({view_type.upper()} View, 6 Features)', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    output_path = os.path.join(output_dir, 'summary_statistics.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Summary plot saved: {output_path}")


# ============================================================================
# MAIN PROCESSING FUNCTION
# ============================================================================

def process_view(view_type: str, model_path: str, scaler_path: str, stats_path: str):
    """Process a single view type"""
    
    print("\n" + "=" * 90)
    print(f"PROCESSING {view_type.upper()} VIEW")
    print("=" * 90)
    
    # Check paths
    if not os.path.exists(model_path):
        print(f"\n⚠️  WARNING: ONNX model not found at {model_path}")
        print(f"Skipping {view_type} view...")
        return None
    
    if not os.path.exists(scaler_path):
        print(f"\n⚠️  WARNING: Scaler not found at {scaler_path}")
        print(f"Skipping {view_type} view...")
        return None
    
    if not os.path.exists(stats_path):
        print(f"\n⚠️  WARNING: Stats file not found at {stats_path}")
        print(f"Skipping {view_type} view...")
        return None
    
    # Discover data folders
    print(f"\nScanning: {PARENT_DIRECTORY}")
    print(f"Looking for: coords_{view_type}.json")
    
    data_folders = discover_data_folders(PARENT_DIRECTORY, view_type)
    
    if len(data_folders) == 0:
        print(f"\n⚠️  WARNING: No valid data folders found with coords_{view_type}.json!")
        print(f"Skipping {view_type} view...")
        return None
    
    print(f"\nFound {len(data_folders)} valid data folders:")
    for i, folder in enumerate(data_folders, 1):
        folder_name = os.path.basename(folder)
        print(f"  {i}. {folder_name}")
    
    # Load model
    print(f"\n{'=' * 70}")
    print("LOADING MODEL")
    print("=" * 70)
    model = ONNXCoordTransform(model_path, scaler_path, stats_path, view_type)
    
    # Load data
    loader = DataLoader(data_folders, view_type)
    samples = loader.load_all_data()
    
    if len(samples) == 0:
        print(f"\n⚠️  WARNING: No samples found for {view_type} view.")
        return None
    
    # Prepare features
    print("\nPreparing features for inference...")
    X = np.array([s['features'] for s in samples], dtype=np.float32)
    
    print(f"Feature shape: {X.shape} (6 features per sample)")
    print(f"Feature names: [view_x, view_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]")
    
    # Make predictions
    print("Running inference...")
    predictions = model.predict(X)
    
    print(f"✓ Generated {len(predictions)} predictions")
    
    # Output directory for this view
    output_dir = f"{OUTPUT_DIR_BASE}_{view_type}"
    
    # Visualize
    visualize_predictions(samples, predictions, output_dir, view_type)
    
    # Calculate metrics
    errors_px = []
    for i, sample in enumerate(samples):
        pred_px = predictions[i] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
        gt_px = sample['gt_pixels']
        error = np.linalg.norm(pred_px - gt_px)
        errors_px.append(error)
    
    errors_px = np.array(errors_px)
    
    results = {
        'view_type': view_type,
        'num_samples': len(samples),
        'num_images': len(set(s['door2_path'] for s in samples)),
        'error_mean': float(errors_px.mean()),
        'error_std': float(errors_px.std()),
        'error_median': float(np.median(errors_px)),
        'error_90th': float(np.percentile(errors_px, 90)),
        'error_max': float(errors_px.max()),
        'output_dir': output_dir
    }
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 90)
    print("ONNX COORDINATE TRANSFORM - INFERENCE & VISUALIZATION (6 FEATURES)")
    print("=" * 90)
    
    results_summary = []
    
    if PROCESS_BOTH_VIEWS:
        # Process both top and bottom views
        views_to_process = [
            ('top', MODEL_PATH_TOP, SCALER_PATH_TOP, STATS_PATH_TOP),
            ('bottom', MODEL_PATH_BOTTOM, SCALER_PATH_BOTTOM, STATS_PATH_BOTTOM)
        ]
    else:
        # Process single view only
        if SINGLE_VIEW_TYPE == 'top':
            views_to_process = [('top', MODEL_PATH_TOP, SCALER_PATH_TOP, STATS_PATH_TOP)]
        else:
            views_to_process = [('bottom', MODEL_PATH_BOTTOM, SCALER_PATH_BOTTOM, STATS_PATH_BOTTOM)]
    
    # Process each view
    for view_type, model_path, scaler_path, stats_path in views_to_process:
        result = process_view(view_type, model_path, scaler_path, stats_path)
        if result:
            results_summary.append(result)
    
    # Final summary
    print("\n" + "=" * 90)
    print("✓ INFERENCE COMPLETE!")
    print("=" * 90)
    
    if len(results_summary) == 0:
        print("\n⚠️  No views were successfully processed. Please check your paths and data.")
        return
    
    print("\n📊 SUMMARY OF RESULTS:\n")
    
    for result in results_summary:
        print(f"{'=' * 90}")
        print(f"{result['view_type'].upper()} VIEW RESULTS")
        print(f"{'=' * 90}")
        print(f"  📁 Output Directory: {result['output_dir']}/")
        print(f"  📊 Samples: {result['num_samples']} ({result['num_images']} unique images)")
        print(f"  🎯 Error Statistics:")
        print(f"     • Mean:   {result['error_mean']:.2f} ± {result['error_std']:.2f} px")
        print(f"     • Median: {result['error_median']:.2f} px")
        print(f"     • 90th %: {result['error_90th']:.2f} px")
        print(f"     • Max:    {result['error_max']:.2f} px")
        print(f"\n  📄 Files generated:")
        print(f"     • Individual predictions: {result['output_dir']}/*_prediction.png")
        print(f"     • Summary statistics: {result['output_dir']}/summary_statistics.png")
        print()
    
    if len(results_summary) == 2:
        print(f"{'=' * 90}")
        print("COMPARISON: TOP vs BOTTOM")
        print(f"{'=' * 90}")
        top_result = next(r for r in results_summary if r['view_type'] == 'top')
        bottom_result = next(r for r in results_summary if r['view_type'] == 'bottom')
        
        print(f"  Mean Error:   TOP={top_result['error_mean']:.2f} px  |  BOTTOM={bottom_result['error_mean']:.2f} px")
        print(f"  Median Error: TOP={top_result['error_median']:.2f} px  |  BOTTOM={bottom_result['error_median']:.2f} px")
        print(f"  90th % Error: TOP={top_result['error_90th']:.2f} px  |  BOTTOM={bottom_result['error_90th']:.2f} px")
        
        better_view = 'TOP' if top_result['error_mean'] < bottom_result['error_mean'] else 'BOTTOM'
        print(f"\n  🏆 Better performance: {better_view} view")
        print()
    
    print("💡 TIP: Check the output directories for detailed visualizations!")


if __name__ == '__main__':
    main()