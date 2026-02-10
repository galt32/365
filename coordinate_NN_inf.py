#!/usr/bin/env python3
"""
=============================================================================
ONNX COORDINATE TRANSFORM - INFERENCE & VISUALIZATION ON REAL IMAGES
=============================================================================
Loads trained ONNX model and visualizes predictions vs ground truth
on actual door2 and top view images.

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

# Path to your trained ONNX model and scaler
MODEL_PATH = './models_onnx2/coord_transform.onnx'
SCALER_PATH = './models_onnx2/scaler.pkl'
STATS_PATH = './dataset/stats.pkl'

# Folders containing your images and coords.json
DATA_FOLDERS = [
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
]

# Output directory for visualizations
OUTPUT_DIR = './predictions_visualization'

# Number of samples to visualize (set to None to visualize all)
NUM_SAMPLES_TO_VISUALIZE = 20


# ============================================================================
# ONNX INFERENCE
# ============================================================================

class ONNXCoordTransform:
    """ONNX Runtime inference for coordinate transformation"""
    
    def __init__(self, onnx_path: str, scaler_path: str, stats_path: str):
        self.session = ort.InferenceSession(onnx_path)
        self.scaler = joblib.load(scaler_path)
        
        with open(stats_path, 'rb') as f:
            self.stats = pickle.load(f)
        
        self.door2_w = self.stats.get('door2_width', 1920)
        self.door2_h = self.stats.get('door2_height', 1080)
        
        print(f"✓ ONNX model loaded: {onnx_path}")
        print(f"  Image dimensions: {self.door2_w}x{self.door2_h}")
    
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
    """Load data from folders and prepare for inference"""
    
    def __init__(self, folders: List[str]):
        self.folders = folders
        self.samples = []
    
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
        """Load all data from folders"""
        print("\n" + "=" * 70)
        print("LOADING DATA FROM FOLDERS")
        print("=" * 70)
        
        for folder in self.folders:
            if not os.path.exists(folder):
                print(f"Folder not found: {folder}")
                continue
            
            coords_file = os.path.join(folder, 'coords.json')
            if not os.path.exists(coords_file):
                print(f"coords.json not found in {folder}")
                continue
            
            print(f"Processing: {os.path.basename(folder)}")
            
            with open(coords_file, 'r') as f:
                coords_data = json.load(f)
            
            for entry in coords_data:
                file1_path = entry['file1_path']  # door2
                file2_path = entry['file2_path']  # top
                
                door2_full_path = os.path.join(folder, file1_path)
                top_full_path = os.path.join(folder, file2_path)
                
                if not os.path.exists(door2_full_path) or not os.path.exists(top_full_path):
                    continue
                
                door2_width, door2_height = self.get_image_dimensions(door2_full_path)
                top_width, top_height = self.get_image_dimensions(top_full_path)
                
                frame_name = Path(file1_path).stem
                door2_folder = os.path.join(folder, 'door2')
                detection_file = os.path.join(door2_folder, f"{frame_name}_detections.json")
                
                fridge_bbox = self.extract_fridge_bbox(detection_file)
                
                image1_coords = entry['image1_coordinates']
                image2_coords = entry['image2_coordinates']
                
                for coord1 in image1_coords:
                    coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                    
                    if coord2 is not None:
                        # Create 6 features: [top_x, top_y, center_x, center_y, width, height]
                        features = np.array([
                            coord2['x'] / top_width,
                            coord2['y'] / top_height,
                            fridge_bbox['center_x'] / door2_width,
                            fridge_bbox['center_y'] / door2_height,
                            fridge_bbox['width'] / door2_width,
                            fridge_bbox['height'] / door2_height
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
                            'top_pixels': np.array([coord2['x'], coord2['y']]),
                            'fridge_bbox': fridge_bbox,
                            'door2_path': door2_full_path,
                            'top_path': top_full_path,
                            'door2_dims': (door2_width, door2_height),
                            'top_dims': (top_width, top_height),
                            'frame_name': frame_name,
                            'point_number': coord1['number']
                        }
                        
                        self.samples.append(sample)
        
        print(f"\nTotal samples loaded: {len(self.samples)}")
        return self.samples


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_predictions(samples: List[Dict], predictions: np.ndarray, output_dir: str):
    """Visualize predictions vs ground truth on actual images"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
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
            top_img = Image.open(sample_list[0][1]['top_path']).convert('RGB')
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
        
        # Top view with GT points
        ax_top = axes[1]
        ax_top.imshow(top_img)
        
        for sample_idx, sample in sample_list:
            top_px = sample['top_pixels']
            point_num = sample['point_number']
            
            # Top view coordinates (blue)
            ax_top.plot(top_px[0], top_px[1], 'bo', markersize=15,
                       markeredgewidth=2, markeredgecolor='white')
            
            ax_top.text(top_px[0], top_px[1] - 30, f'#{point_num}',
                       fontsize=10, color='white', fontweight='bold',
                       ha='center', va='bottom',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.7))
        
        ax_top.set_title('Top View - Input Points', fontsize=14, fontweight='bold')
        ax_top.axis('off')
        
        # Save
        frame_name = sample_list[0][1]['frame_name']
        output_path = os.path.join(output_dir, f'{frame_name}_prediction.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved: {os.path.basename(output_path)} (Avg error: {avg_error:.2f} px)")
    
    # Create summary plot
    create_summary_plot(samples, predictions, errors_px, output_dir)


def create_summary_plot(samples: List[Dict], predictions: np.ndarray, errors_px: np.ndarray, output_dir: str):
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
   • Width: {samples[0]['door2_dims'][0]} px
   • Height: {samples[0]['door2_dims'][1]} px
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0', 
                      alpha=0.8, edgecolor='#333333', linewidth=2))
    
    fig.suptitle('Coordinate Transformation - Prediction Summary', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    output_path = os.path.join(output_dir, 'summary_statistics.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Summary plot saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("ONNX COORDINATE TRANSFORM - INFERENCE & VISUALIZATION")
    print("=" * 70)
    
    # Check paths
    if not os.path.exists(MODEL_PATH):
        print(f"\nERROR: ONNX model not found at {MODEL_PATH}")
        print("Please update MODEL_PATH in the script")
        return
    
    if not os.path.exists(SCALER_PATH):
        print(f"\nERROR: Scaler not found at {SCALER_PATH}")
        print("Please update SCALER_PATH in the script")
        return
    
    if not os.path.exists(STATS_PATH):
        print(f"\nERROR: Stats file not found at {STATS_PATH}")
        print("Please update STATS_PATH in the script")
        return
    
    # Load model
    print("\nLoading ONNX model...")
    model = ONNXCoordTransform(MODEL_PATH, SCALER_PATH, STATS_PATH)
    
    # Load data
    loader = DataLoader(DATA_FOLDERS)
    samples = loader.load_all_data()
    
    if len(samples) == 0:
        print("\nNo samples found. Please check your DATA_FOLDERS paths.")
        return
    
    # Prepare features
    print("\nPreparing features for inference...")
    X = np.array([s['features'] for s in samples], dtype=np.float32)
    
    # Make predictions
    print("Running inference...")
    predictions = model.predict(X)
    
    print(f"✓ Generated {len(predictions)} predictions")
    
    # Visualize
    visualize_predictions(samples, predictions, OUTPUT_DIR)
    
    print("\n" + "=" * 70)
    print("✓ VISUALIZATION COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved in: {OUTPUT_DIR}/")
    print(f"   • Individual predictions: {OUTPUT_DIR}/*_prediction.png")
    print(f"   • Summary statistics: {OUTPUT_DIR}/summary_statistics.png")


if __name__ == '__main__':
    main()