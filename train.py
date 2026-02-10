"""
YOLOv11 Small Model Training Script for Fridge Product Detection
================================================================
Features:
- Filters out images without bounding boxes
- Heavy augmentations including rotations to prevent position memorization
- Support for multiple YOLO format dataset subfolders
- Configurable random crop augmentation
- Saves 50 random samples with bboxes for verification
- No argument parsers - all config inside script
"""

import os
import shutil
import random
import yaml
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm

# ============================================================================
# CONFIGURATION - Modify these settings as needed
# ============================================================================

CONFIG = {
    # Dataset paths - list of 4 YOLO format dataset folders
    # Each should have images/ and labels/ subfolders (with optional train/val splits)
    "dataset_folders": [
        "/home/ngoltyakov/36re/data/135/",
        "/home/ngoltyakov/36re/data/136/",
        "/home/ngoltyakov/36re/data/137/",
        "/home/ngoltyakov/36re/data/138/",
        "/home/ngoltyakov/36re/data/139/",
        "/home/ngoltyakov/36re/data/140/",
        "/home/ngoltyakov/36re/data/141/",
        "/home/ngoltyakov/36re/data/142/",
        "/home/ngoltyakov/36re/data/143/",
        "/home/ngoltyakov/36re/data/144/",
        "/home/ngoltyakov/36re/data/145/",
        "/home/ngoltyakov/36re/data/146/",
        "/home/ngoltyakov/36re/data/147/",
        "/home/ngoltyakov/36re/data/148/",
        "/home/ngoltyakov/36re/data/149/",
        "/home/ngoltyakov/36re/data/150/",
        "/home/ngoltyakov/36re/data/151/",
        "/home/ngoltyakov/36re/data/314/",
        "/home/ngoltyakov/36re/data/315/",
        "/home/ngoltyakov/36re/data/324/",
        "/home/ngoltyakov/36re/data/326/",
        "/home/ngoltyakov/36re/data/327/",
        "/home/ngoltyakov/36re/data/328/",
        "/home/ngoltyakov/36re/data/329/",
        "/home/ngoltyakov/36re/data/330/",
        "/home/ngoltyakov/36re/data/331/",
        "/home/ngoltyakov/36re/data/332/",
        "/home/ngoltyakov/36re/data/333/",
        "/home/ngoltyakov/36re/data/344/",
        "/home/ngoltyakov/36re/data/345/",
        "/home/ngoltyakov/36re/data/346/",
        "/home/ngoltyakov/36re/data/347/",
        "/home/ngoltyakov/36re/data/348/",
        "/home/ngoltyakov/36re/data/349/",
        "/home/ngoltyakov/36re/data/350/",
        "/home/ngoltyakov/36re/data/351/",
        "/home/ngoltyakov/36re/data/352/",
        "/home/ngoltyakov/36re/data/353/",
    ],
    
    # Output paths
    "output_dir": "./merged_dataset",
    "project_name": "fridge_detection",
    "experiment_name": "yolov11s_augmented",
    
    # Model settings
    "model_size": "yolo11s.pt",  # YOLOv11 small
    "pretrained": True,
    
    # Training settings
    "epochs": 300,
    "batch_size": 16,
    "img_size": 640,
    "workers": 8,
    "device": "0",  # GPU device, use "cpu" for CPU training
    
    # Train/Val split
    "val_split": 0.15,
    "seed": 42,
    
    # Class names for your fridge products dataset
    "class_names": [
        "refrigerator",  # class 0 ✓
        "shelf",         # class 1 ✓
        "product",       # class 2 ✓
    ],
    
    # ==========================================
    # AUGMENTATION SETTINGS
    # ==========================================
    
    # Toggle random crop augmentation ON/OFF
    "use_random_crop": True,
    
    # Heavy augmentations for preventing position memorization
    "augmentations": {
        # ---- Geometric transforms (CRITICAL for position invariance) ----
        "degrees": 90.0,        # Rotation range (-90 to +90 degrees) - KEY FOR FRIDGE!
        "translate": 0.2,       # Translation range (fraction of image)
        "scale": 0.5,           # Scale range (0.5 to 1.5)
        "shear": 10.0,          # Shear range (degrees)
        "perspective": 0.001,   # Perspective transform
        "flipud": 0.3,          # Vertical flip probability
        "fliplr": 0.5,          # Horizontal flip probability
        
        # ---- Color augmentations ----
        "hsv_h": 0.015,         # Hue shift
        "hsv_s": 0.7,           # Saturation shift
        "hsv_v": 0.4,           # Value/brightness shift
        
        # ---- Mosaic and mixup (great for varied positioning) ----
        "mosaic": 1.0,          # Mosaic augmentation probability
        "mixup": 0.15,          # Mixup augmentation probability
        "copy_paste": 0.1,      # Copy-paste augmentation
        
        # ---- Additional augmentations ----
        "erasing": 0.4,         # Random erasing probability
        "crop_fraction": 0.5,   # Random crop fraction (when enabled)
    },
    
    # Filter settings
    "filter_empty_annotations": True,  # Remove images without bboxes
    "min_bbox_area": 100,              # Minimum bbox area in pixels (optional)
    
    # Verification settings
    "save_verification_samples": True,  # Save samples with drawn bboxes
    "num_verification_samples": 50,     # Number of samples to save
    "verification_output_dir": "./verification_samples",  # Where to save samples
}

# Colors for different classes (BGR format for OpenCV)
CLASS_COLORS = [
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (128, 255, 0),  # Light green
    (255, 128, 0),  # Light blue
    (128, 0, 255),  # Purple
    (0, 128, 255),  # Orange
    (255, 128, 128),
    (128, 255, 128),
    (128, 128, 255),
    (200, 200, 0),
    (200, 0, 200),
    (0, 200, 200),
]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def check_annotation_valid(label_path: Path, min_area: int = 0, img_size: int = 640) -> bool:
    """
    Check if annotation file exists and contains valid bounding boxes.
    
    Args:
        label_path: Path to the label file
        min_area: Minimum bbox area threshold
        img_size: Image size for area calculation
        
    Returns:
        True if valid annotations exist, False otherwise
    """
    if not label_path.exists():
        return False
    
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) == 0:
            return False
        
        valid_boxes = 0
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                # YOLO format: class x_center y_center width height
                try:
                    _, x, y, w, h = map(float, parts[:5])
                    
                    # Check if bbox is valid
                    if 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1:
                        # Calculate approximate area
                        area = (w * img_size) * (h * img_size)
                        if area >= min_area:
                            valid_boxes += 1
                except ValueError:
                    continue
        
        return valid_boxes > 0
    
    except Exception as e:
        print(f"Error reading {label_path}: {e}")
        return False


def find_image_label_pairs(dataset_folder: Path) -> List[Tuple[Path, Path]]:
    """
    Find all valid image-label pairs in a YOLO format dataset folder.
    Supports multiple folder structures.
    
    Args:
        dataset_folder: Path to dataset folder
        
    Returns:
        List of (image_path, label_path) tuples
    """
    pairs = []
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    
    # Check for standard YOLO folder structure
    images_dir = dataset_folder / "images"
    labels_dir = dataset_folder / "labels"
    
    # Also check for train/val/test subfolders
    possible_splits = ["", "train", "val", "test", "valid"]
    
    for split in possible_splits:
        if split:
            img_folder = images_dir / split
            lbl_folder = labels_dir / split
        else:
            img_folder = images_dir
            lbl_folder = labels_dir
        
        if not img_folder.exists():
            continue
        
        for img_path in img_folder.iterdir():
            if img_path.suffix.lower() in image_extensions:
                # Find corresponding label file
                label_path = lbl_folder / (img_path.stem + ".txt")
                pairs.append((img_path, label_path))
    
    # If no standard structure found, try flat structure
    if len(pairs) == 0:
        # Try flat structure (images and labels in same or parallel folders)
        for img_path in dataset_folder.rglob("*"):
            if img_path.suffix.lower() in image_extensions:
                # Try to find label in various locations
                possible_label_paths = [
                    img_path.parent / (img_path.stem + ".txt"),
                    img_path.parent.parent / "labels" / (img_path.stem + ".txt"),
                ]
                for label_path in possible_label_paths:
                    if label_path.exists():
                        pairs.append((img_path, label_path))
                        break
    
    return pairs


def draw_bboxes_on_image(
    image_path: Path,
    label_path: Path,
    class_names: List[str],
    output_path: Path
) -> bool:
    """
    Draw bounding boxes on an image and save it.
    
    Args:
        image_path: Path to the image
        label_path: Path to the label file
        class_names: List of class names
        output_path: Path to save the annotated image
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Failed to read image: {image_path}")
            return False
        
        h, w = img.shape[:2]
        
        # Read labels
        if not label_path.exists():
            print(f"Label file not found: {label_path}")
            return False
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        # Draw each bounding box
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    class_id = int(parts[0])
                    x_center, y_center, bbox_w, bbox_h = map(float, parts[1:5])
                    
                    # Convert YOLO format to pixel coordinates
                    x1 = int((x_center - bbox_w / 2) * w)
                    y1 = int((y_center - bbox_h / 2) * h)
                    x2 = int((x_center + bbox_w / 2) * w)
                    y2 = int((y_center + bbox_h / 2) * h)
                    
                    # Clip to image boundaries
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w - 1))
                    y2 = max(0, min(y2, h - 1))
                    
                    # Get color for this class
                    color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
                    
                    # Draw rectangle
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    
                    # Get class name
                    if class_id < len(class_names):
                        class_name = class_names[class_id]
                    else:
                        class_name = f"class_{class_id}"
                    
                    # Draw label background
                    label_text = f"{class_name} ({class_id})"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.5
                    thickness = 1
                    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
                    
                    # Draw filled rectangle for text background
                    cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w + 4, y1), color, -1)
                    
                    # Draw text
                    cv2.putText(img, label_text, (x1 + 2, y1 - 5), font, font_scale, (255, 255, 255), thickness)
                    
                except (ValueError, IndexError) as e:
                    continue
        
        # Add image info at bottom
        info_text = f"File: {image_path.name} | Size: {w}x{h} | Boxes: {len(lines)}"
        cv2.putText(img, info_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Save annotated image
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img)
        return True
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False


def save_verification_samples(
    output_dir: str,
    class_names: List[str],
    verification_dir: str,
    num_samples: int = 50
):
    """
    Save random samples with bounding boxes drawn for visual verification.
    
    Args:
        output_dir: Path to merged dataset directory
        class_names: List of class names
        verification_dir: Directory to save verification samples
        num_samples: Number of samples to save
    """
    print("\n" + "="*60)
    print("SAVING VERIFICATION SAMPLES")
    print("="*60)
    
    output_path = Path(output_dir)
    verification_path = Path(verification_dir)
    
    # Clean verification directory
    if verification_path.exists():
        shutil.rmtree(verification_path)
    verification_path.mkdir(parents=True, exist_ok=True)
    
    # Collect all image-label pairs from merged dataset
    all_pairs = []
    
    for split in ["train", "val"]:
        images_dir = output_path / "images" / split
        labels_dir = output_path / "labels" / split
        
        if not images_dir.exists():
            continue
        
        for img_path in images_dir.iterdir():
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                label_path = labels_dir / (img_path.stem + ".txt")
                if label_path.exists():
                    all_pairs.append((img_path, label_path, split))
    
    if len(all_pairs) == 0:
        print("⚠️  No samples found for verification!")
        return
    
    # Select random samples
    num_samples = min(num_samples, len(all_pairs))
    selected_samples = random.sample(all_pairs, num_samples)
    
    print(f"📸 Saving {num_samples} random samples with bounding boxes...")
    
    success_count = 0
    for idx, (img_path, label_path, split) in enumerate(tqdm(selected_samples, desc="Drawing bboxes")):
        output_filename = f"{idx:03d}_{split}_{img_path.stem}.jpg"
        output_file = verification_path / output_filename
        
        if draw_bboxes_on_image(img_path, label_path, class_names, output_file):
            success_count += 1
    
    print(f"\n✅ Saved {success_count}/{num_samples} verification samples to: {verification_path}")
    print(f"   Please check these images to verify bounding boxes are correct!")
    
    # Create a summary file
    summary_path = verification_path / "README.txt"
    with open(summary_path, 'w') as f:
        f.write("VERIFICATION SAMPLES\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total samples saved: {success_count}\n")
        f.write(f"From dataset: {output_dir}\n\n")
        f.write("Class Names:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {i}: {name}\n")
        f.write("\n")
        f.write("Color Legend:\n")
        for i, name in enumerate(class_names):
            color = CLASS_COLORS[i % len(CLASS_COLORS)]
            f.write(f"  {name}: BGR{color}\n")
        f.write("\n")
        f.write("Please verify:\n")
        f.write("  1. Bounding boxes are correctly positioned\n")
        f.write("  2. Class labels are correct\n")
        f.write("  3. All objects are annotated\n")
        f.write("  4. No corrupted images\n")


def merge_datasets(
    dataset_folders: List[str],
    output_dir: str,
    filter_empty: bool = True,
    min_bbox_area: int = 0,
    val_split: float = 0.15,
    seed: int = 42
) -> Tuple[int, int]:
    """
    Merge multiple YOLO format datasets into one, with optional filtering.
    
    Args:
        dataset_folders: List of paths to YOLO format dataset folders
        output_dir: Output directory for merged dataset
        filter_empty: Whether to filter out images without annotations
        min_bbox_area: Minimum bbox area threshold
        val_split: Fraction of data for validation
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_count, val_count)
    """
    random.seed(seed)
    
    output_path = Path(output_dir)
    
    # Clean output directory if exists
    if output_path.exists():
        print(f"⚠️  Removing existing merged dataset at {output_path}")
        shutil.rmtree(output_path)
    
    # Create output directory structure
    for split in ["train", "val"]:
        (output_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_path / "labels" / split).mkdir(parents=True, exist_ok=True)
    
    # Collect all valid pairs from all datasets
    all_pairs = []
    
    print("\n" + "="*60)
    print("SCANNING DATASETS")
    print("="*60)
    
    for folder in dataset_folders:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"⚠️  Warning: Dataset folder not found: {folder}")
            continue
        
        print(f"\n📁 Scanning: {folder}")
        pairs = find_image_label_pairs(folder_path)
        
        valid_pairs = []
        skipped = 0
        
        for img_path, label_path in tqdm(pairs, desc="Checking annotations"):
            if filter_empty:
                if check_annotation_valid(label_path, min_bbox_area):
                    valid_pairs.append((img_path, label_path))
                else:
                    skipped += 1
            else:
                if label_path.exists():
                    valid_pairs.append((img_path, label_path))
                else:
                    skipped += 1
        
        all_pairs.extend(valid_pairs)
        print(f"   ✓ Found {len(valid_pairs)} valid samples")
        if filter_empty or skipped > 0:
            print(f"   ✗ Filtered {skipped} empty/invalid samples")
    
    if len(all_pairs) == 0:
        raise ValueError("No valid image-label pairs found in any dataset!")
    
    # Shuffle and split
    random.shuffle(all_pairs)
    
    val_count = int(len(all_pairs) * val_split)
    train_count = len(all_pairs) - val_count
    
    train_pairs = all_pairs[:train_count]
    val_pairs = all_pairs[train_count:]
    
    print(f"\n📊 Dataset Split:")
    print(f"   Total valid samples: {len(all_pairs)}")
    print(f"   Training:   {train_count} samples ({(1-val_split)*100:.1f}%)")
    print(f"   Validation: {val_count} samples ({val_split*100:.1f}%)")
    
    # Copy files to merged dataset
    print("\n📦 Creating merged dataset...")
    
    for split, pairs in [("train", train_pairs), ("val", val_pairs)]:
        for idx, (img_path, label_path) in enumerate(tqdm(pairs, desc=f"Copying {split}")):
            # Generate unique filename to avoid conflicts
            new_name = f"{split}_{idx:06d}"
            new_img_name = new_name + img_path.suffix.lower()
            new_label_name = new_name + ".txt"
            
            # Copy image
            dst_img = output_path / "images" / split / new_img_name
            shutil.copy2(img_path, dst_img)
            
            # Copy label
            dst_label = output_path / "labels" / split / new_label_name
            shutil.copy2(label_path, dst_label)
    
    return train_count, val_count


def create_data_yaml(
    output_dir: str,
    class_names: List[str],
    yaml_path: Optional[str] = None
) -> str:
    """
    Create YOLO format data.yaml configuration file.
    
    Args:
        output_dir: Path to merged dataset directory
        class_names: List of class names
        yaml_path: Optional custom path for yaml file
        
    Returns:
        Path to created yaml file
    """
    output_path = Path(output_dir)
    
    if yaml_path is None:
        yaml_path = output_path / "data.yaml"
    else:
        yaml_path = Path(yaml_path)
    
    data_config = {
        "path": str(output_path.absolute()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
    
    print(f"\n✅ Created data.yaml at: {yaml_path}")
    return str(yaml_path)


def get_augmentation_params(config: dict) -> dict:
    """
    Prepare augmentation parameters for YOLO training.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary of augmentation parameters
    """
    aug = config["augmentations"]
    
    params = {
        # Geometric transforms (key for position invariance!)
        "degrees": aug["degrees"],
        "translate": aug["translate"],
        "scale": aug["scale"],
        "shear": aug["shear"],
        "perspective": aug["perspective"],
        "flipud": aug["flipud"],
        "fliplr": aug["fliplr"],
        
        # Color augmentations
        "hsv_h": aug["hsv_h"],
        "hsv_s": aug["hsv_s"],
        "hsv_v": aug["hsv_v"],
        
        # Advanced augmentations
        "mosaic": aug["mosaic"],
        "mixup": aug["mixup"],
        "copy_paste": aug["copy_paste"],
        "erasing": aug["erasing"],
    }
    
    # Add random crop if enabled
    if config["use_random_crop"]:
        params["crop_fraction"] = aug["crop_fraction"]
    
    return params


def print_config_summary(config: dict):
    """Print a summary of the training configuration."""
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION SUMMARY")
    print("="*60)
    
    print(f"\n🔧 Model Settings:")
    print(f"   Model: {config['model_size']}")
    print(f"   Pretrained: {config['pretrained']}")
    
    print(f"\n📚 Training Parameters:")
    print(f"   Epochs: {config['epochs']}")
    print(f"   Batch Size: {config['batch_size']}")
    print(f"   Image Size: {config['img_size']}")
    print(f"   Device: {config['device']}")
    
    print(f"\n🎨 Augmentation Settings:")
    print(f"   Random Crop: {'✓ Enabled' if config['use_random_crop'] else '✗ Disabled'}")
    aug = config['augmentations']
    print(f"   Rotation Range: ±{aug['degrees']}°")
    print(f"   Translation: ±{aug['translate']*100:.0f}%")
    print(f"   Scale Range: {1-aug['scale']:.1f}x - {1+aug['scale']:.1f}x")
    print(f"   Shear: ±{aug['shear']}°")
    print(f"   Horizontal Flip: {aug['fliplr']*100:.0f}%")
    print(f"   Vertical Flip: {aug['flipud']*100:.0f}%")
    print(f"   Mosaic: {aug['mosaic']*100:.0f}%")
    print(f"   Mixup: {aug['mixup']*100:.0f}%")
    print(f"   Copy-Paste: {aug['copy_paste']*100:.0f}%")
    print(f"   Random Erasing: {aug['erasing']*100:.0f}%")
    
    print(f"\n🏷️  Classes ({len(config['class_names'])}):")
    for i, name in enumerate(config['class_names']):
        print(f"   {i}: {name}")
    
    print(f"\n📂 Dataset Folders ({len(config['dataset_folders'])}):")
    for i, folder in enumerate(config['dataset_folders']):
        print(f"   {i+1}. {folder}")
    
    print(f"\n🔍 Verification Settings:")
    print(f"   Save Samples: {'✓ Yes' if config['save_verification_samples'] else '✗ No'}")
    if config['save_verification_samples']:
        print(f"   Num Samples: {config['num_verification_samples']}")
        print(f"   Output Dir: {config['verification_output_dir']}")


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train():
    """Main training function."""
    
    # Check for ultralytics
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics package found")
    except ImportError:
        print("❌ Error: ultralytics package not found!")
        print("   Install with: pip install ultralytics")
        print("   Or: pip install ultralytics --break-system-packages")
        return None
    
    print("\n" + "="*60)
    print("🧊 YOLOv11 FRIDGE PRODUCT DETECTION TRAINING")
    print("="*60)
    
    # Print configuration summary
    print_config_summary(CONFIG)
    
    # Step 1: Merge and filter datasets
    print("\n" + "="*60)
    print("STEP 1: PREPARING DATASET")
    print("="*60)
    
    train_count, val_count = merge_datasets(
        dataset_folders=CONFIG["dataset_folders"],
        output_dir=CONFIG["output_dir"],
        filter_empty=CONFIG["filter_empty_annotations"],
        min_bbox_area=CONFIG["min_bbox_area"],
        val_split=CONFIG["val_split"],
        seed=CONFIG["seed"]
    )
    
    # Step 1.5: Save verification samples with bboxes
    if CONFIG["save_verification_samples"]:
        save_verification_samples(
            output_dir=CONFIG["output_dir"],
            class_names=CONFIG["class_names"],
            verification_dir=CONFIG["verification_output_dir"],
            num_samples=CONFIG["num_verification_samples"]
        )
    
    # Step 2: Create data.yaml
    data_yaml_path = create_data_yaml(
        output_dir=CONFIG["output_dir"],
        class_names=CONFIG["class_names"]
    )
    
    # Step 3: Initialize model
    print("\n" + "="*60)
    print("STEP 2: INITIALIZING MODEL")
    print("="*60)
    
    model = YOLO(CONFIG["model_size"])
    print(f"✅ Loaded model: {CONFIG['model_size']}")
    
    # Step 4: Get augmentation parameters
    aug_params = get_augmentation_params(CONFIG)
    
    # Step 5: Start training
    print("\n" + "="*60)
    print("STEP 3: STARTING TRAINING")
    print("="*60)
    print(f"\n🚀 Training for {CONFIG['epochs']} epochs...")
    print(f"   Output directory: {CONFIG['project_name']}/{CONFIG['experiment_name']}")
    
    # Train the model with all augmentations
    results = model.train(
        data=data_yaml_path,
        epochs=CONFIG["epochs"],
        imgsz=CONFIG["img_size"],
        batch=CONFIG["batch_size"],
        workers=CONFIG["workers"],
        device=CONFIG["device"],
        project=CONFIG["project_name"],
        name=CONFIG["experiment_name"],
        
        # === Augmentation parameters ===
        **aug_params,
        
        # === Additional training settings ===
        patience=20,              # Early stopping patience
        save=True,                # Save checkpoints
        save_period=10,           # Save every N epochs
        cache=True,               # Cache images for faster training
        pretrained=CONFIG["pretrained"],
        
        # Optimizer settings
        optimizer="AdamW",
        lr0=0.001,                # Initial learning rate
        lrf=0.01,                 # Final learning rate factor
        momentum=0.937,
        weight_decay=0.0005,
        
        # Warmup settings
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Loss weights
        box=7.5,                  # Box loss weight
        cls=0.5,                  # Classification loss weight
        dfl=1.5,                  # DFL loss weight
        
        # Mosaic settings
        close_mosaic=10,          # Disable mosaic for last N epochs
        
        # Validation and logging
        val=True,
        plots=True,
        verbose=True,
    )
    
    # Step 6: Print results
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    
    # Get model paths
    best_model_path = Path(CONFIG["project_name"]) / CONFIG["experiment_name"] / "weights" / "best.pt"
    last_model_path = Path(CONFIG["project_name"]) / CONFIG["experiment_name"] / "weights" / "last.pt"
    
    print(f"\n📊 Results saved to: {CONFIG['project_name']}/{CONFIG['experiment_name']}")
    print(f"   Best model: {best_model_path}")
    print(f"   Last model: {last_model_path}")
    
    # Run validation on best model
    if best_model_path.exists():
        print("\n🔍 Running final validation on best model...")
        best_model = YOLO(str(best_model_path))
        val_results = best_model.val(data=data_yaml_path)
        
        print(f"\n📈 Final Validation Metrics:")
        print(f"   mAP50:    {val_results.box.map50:.4f}")
        print(f"   mAP50-95: {val_results.box.map:.4f}")
        print(f"   Precision: {val_results.box.mp:.4f}")
        print(f"   Recall:    {val_results.box.mr:.4f}")
    
    return results


# ============================================================================
# INFERENCE HELPER (BONUS)
# ============================================================================

def predict_image(image_path: str, model_path: str = None, conf_threshold: float = 0.25):
    """
    Run inference on a single image using the trained model.
    
    Args:
        image_path: Path to image
        model_path: Path to trained model (uses best.pt if None)
        conf_threshold: Confidence threshold
    """
    from ultralytics import YOLO
    
    if model_path is None:
        model_path = Path(CONFIG["project_name"]) / CONFIG["experiment_name"] / "weights" / "best.pt"
    
    model = YOLO(str(model_path))
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True,
        save_txt=True,
    )
    
    return results


# ============================================================================
# ENTRY POINT
# ============================================================================
def analyze_model_confidence():
    """Analyze the trained model's optimal confidence threshold."""
    from ultralytics import YOLO
    import matplotlib.pyplot as plt
    
    model_path = "fridge_detection/yolov11s_augmented5/weights/best.pt"
    model = YOLO(model_path)
    
    # Run validation with different confidence thresholds
    print("\n" + "="*60)
    print("CONFIDENCE THRESHOLD ANALYSIS")
    print("="*60)
    
    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
    results_data = []
    
    for conf in thresholds:
        print(f"\nTesting conf={conf:.2f}...")
        
        # Run validation
        metrics = model.val(
            data="./merged_dataset/data.yaml",
            conf=conf,
            verbose=False
        )
        
        precision = metrics.box.mp  # mean precision
        recall = metrics.box.mr     # mean recall
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        results_data.append({
            'conf': conf,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'map50': metrics.box.map50,
            'map50_95': metrics.box.map
        })
        
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  mAP50:     {metrics.box.map50:.4f}")
    
    # Find best F1 score
    best_f1 = max(results_data, key=lambda x: x['f1'])
    best_precision = max(results_data, key=lambda x: x['precision'])
    best_recall = max(results_data, key=lambda x: x['recall'])
    
    print("\n" + "="*60)
    print("RECOMMENDATIONS:")
    print("="*60)
    print(f"\n🎯 Best F1 Score:  conf={best_f1['conf']:.2f} (F1={best_f1['f1']:.4f})")
    print(f"   → Balanced detection (recommended for most cases)")
    
    print(f"\n🎯 Best Precision: conf={best_precision['conf']:.2f} (P={best_precision['precision']:.4f})")
    print(f"   → Fewer false positives (use when accuracy is critical)")
    
    print(f"\n🎯 Best Recall:    conf={best_recall['conf']:.2f} (R={best_recall['recall']:.4f})")
    print(f"   → Catch more objects (use when missing objects is worse)")
    
    return results_data

if __name__ == "__main__":
    # Run training
    results = train()
    results = analyze_model_confidence()
    # Example: Run prediction after training
    # predict_image("path/to/test/image.jpg")