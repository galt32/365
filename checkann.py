"""
YOLO Dataset Annotation Visualizer (Updated for YAML format)
This script reads YOLO format annotations with data.yaml configuration
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
import yaml


def read_yolo_annotation(annotation_path):
    """
    Read YOLO format annotation file.
    Format: class_id x_center y_center width height (all normalized 0-1)
    
    Returns:
        list of tuples: [(class_id, x_center, y_center, width, height), ...]
    """
    annotations = []
    if os.path.exists(annotation_path):
        with open(annotation_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    annotations.append((class_id, x_center, y_center, width, height))
    return annotations


def load_data_yaml(yaml_path):
    """
    Load YOLO data.yaml configuration file.
    
    Returns:
        dict: Configuration dictionary
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data


def read_image_list(txt_path):
    """
    Read train.txt or val.txt file containing image paths.
    
    Returns:
        list: List of image paths
    """
    image_paths = []
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    image_paths.append(line)
    return image_paths


def convert_yolo_to_bbox(x_center, y_center, width, height, img_width, img_height):
    """
    Convert YOLO format (normalized) to pixel coordinates.
    
    Returns:
        tuple: (x1, y1, x2, y2) in pixel coordinates
    """
    x1 = int((x_center - width / 2) * img_width)
    y1 = int((y_center - height / 2) * img_height)
    x2 = int((x_center + width / 2) * img_width)
    y2 = int((y_center + height / 2) * img_height)
    return x1, y1, x2, y2


def generate_colors(num_classes):
    """
    Generate distinct colors for each class.
    
    Returns:
        list: List of BGR color tuples
    """
    np.random.seed(42)
    colors = []
    for i in range(num_classes):
        colors.append((
            int(np.random.randint(0, 255)),
            int(np.random.randint(0, 255)),
            int(np.random.randint(0, 255))
        ))
    return colors


def visualize_annotations(image_path, annotation_path, class_names, colors, output_path):
    """
    Visualize annotations on an image and save it.
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not read image {image_path}")
        return False
    
    img_height, img_width = image.shape[:2]
    
    # Read annotations
    annotations = read_yolo_annotation(annotation_path)
    
    if not annotations:
        print(f"Info: No annotations for {os.path.basename(image_path)}")
    
    # Draw bounding boxes
    for class_id, x_center, y_center, width, height in annotations:
        # Convert YOLO format to pixel coordinates
        x1, y1, x2, y2 = convert_yolo_to_bbox(x_center, y_center, width, height, img_width, img_height)
        
        # Get color for this class
        color = colors[class_id % len(colors)]
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label
        if class_id < len(class_names):
            label = f"{class_names[class_id]}"
        else:
            label = f"Class {class_id}"
        
        # Draw label background
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            image,
            (x1, y1 - label_height - baseline - 5),
            (x1 + label_width, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            image,
            label,
            (x1, y1 - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    # Save visualized image
    cv2.imwrite(output_path, image)
    return True


def get_label_path(image_path, dataset_root):
    """
    Convert image path to corresponding label path.
    Handles common YOLO structures: images->labels, img->labels, etc.
    """
    image_path = Path(image_path)
    
    # If path is absolute, use it directly
    if image_path.is_absolute():
        img_str = str(image_path)
    else:
        # Combine with dataset root
        img_str = str(Path(dataset_root) / image_path)
    
    # Replace common image folder names with 'labels'
    for img_folder in ['images', 'img', 'imgs', 'image']:
        if f'/{img_folder}/' in img_str or f'\\{img_folder}\\' in img_str:
            label_str = img_str.replace(f'/{img_folder}/', '/labels/').replace(f'\\{img_folder}\\', '\\labels\\')
            break
    else:
        # If no standard folder found, try to find labels folder
        label_str = img_str.replace('/images/', '/labels/').replace('\\images\\', '\\labels\\')
    
    # Change extension to .txt
    label_path = Path(label_str).with_suffix('.txt')
    
    return str(label_path)


def process_dataset(dataset_path, output_path, split='train'):
    """
    Process YOLO dataset with data.yaml format.
    
    Args:
        dataset_path: Path to dataset root directory
        output_path: Path to save visualized images
        split: Which split to process ('train', 'val', 'test', or 'all')
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load data.yaml
    yaml_path = dataset_path / 'data.yaml'
    if not yaml_path.exists():
        print(f"Error: data.yaml not found at {yaml_path}")
        return
    
    print(f"Loading configuration from {yaml_path}")
    config = load_data_yaml(str(yaml_path))
    
    # Get class names
    class_names = config.get('names', [])
    if isinstance(class_names, dict):
        # Sometimes names is a dict like {0: 'person', 1: 'car'}
        class_names = [class_names[i] for i in sorted(class_names.keys())]
    
    print(f"Found {len(class_names)} classes: {class_names}")
    
    # Generate colors
    colors = generate_colors(len(class_names))
    
    # Determine which splits to process
    splits_to_process = []
    if split == 'all':
        for s in ['train', 'val', 'test']:
            if s in config:
                splits_to_process.append(s)
    else:
        if split in config:
            splits_to_process = [split]
        else:
            print(f"Error: Split '{split}' not found in data.yaml")
            return
    
    total_processed = 0
    
    for current_split in splits_to_process:
        print(f"\nProcessing {current_split} split...")
        
        # Get image list
        split_info = config[current_split]
        image_list = []
        
        # Check if it's a path to a txt file or a directory
        if isinstance(split_info, str):
            split_path = Path(split_info)
            if not split_path.is_absolute():
                split_path = dataset_path / split_path
            
            if split_path.suffix == '.txt':
                # It's a file containing image paths
                image_list = read_image_list(str(split_path))
            elif split_path.is_dir():
                # It's a directory containing images
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
                image_list = [str(f) for f in split_path.iterdir() 
                             if f.suffix.lower() in image_extensions]
        
        if not image_list:
            print(f"Warning: No images found for {current_split} split")
            continue
        
        print(f"Found {len(image_list)} images in {current_split} split")
        
        # Create output subdirectory for this split
        split_output_path = output_path / current_split
        split_output_path.mkdir(parents=True, exist_ok=True)
        
        processed_count = 0
        
        for img_path_str in image_list:
            # Handle relative paths
            img_path = Path(img_path_str)
            if not img_path.is_absolute():
                img_path = dataset_path / img_path
            
            # If path doesn't exist, try removing 'data/' prefix (common issue)
            if not img_path.exists():
                img_path_str_cleaned = img_path_str
                if img_path_str_cleaned.startswith('data/') or img_path_str_cleaned.startswith('data\\'):
                    img_path_str_cleaned = img_path_str_cleaned[5:]  # Remove 'data/'
                    img_path = dataset_path / img_path_str_cleaned
                
                # Still doesn't exist? Try other common variations
                if not img_path.exists():
                    # Try without any prefix directories
                    parts = Path(img_path_str).parts
                    if 'images' in parts:
                        idx = parts.index('images')
                        img_path_str_cleaned = str(Path(*parts[idx:]))
                        img_path = dataset_path / img_path_str_cleaned
            
            if not img_path.exists():
                print(f"Warning: Image not found: {img_path}")
                print(f"  Original path in txt: {img_path_str}")
                continue
            
            # Get corresponding label file
            label_path = get_label_path(str(img_path), dataset_path)
            
            if not os.path.exists(label_path):
                print(f"Warning: No annotation found for {img_path.name}")
                # Still save the image without boxes
            
            # Output file path
            output_file = split_output_path / img_path.name
            
            # Visualize and save
            success = visualize_annotations(
                str(img_path),
                label_path,
                class_names,
                colors,
                str(output_file)
            )
            
            if success:
                processed_count += 1
                total_processed += 1
                if processed_count % 10 == 0:
                    print(f"Processed {processed_count}/{len(image_list)} images...")
        
        print(f"Completed {current_split}: {processed_count} images processed")
    
    print(f"\n{'='*60}")
    print(f"Total images processed: {total_processed}")
    print(f"Visualized images saved to: {output_path}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Visualize YOLO dataset annotations (YAML format)')
    parser.add_argument(
        'dataset_path',
        type=str,
        help='Path to YOLO dataset root directory (containing data.yaml)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='visualized_annotations',
        help='Output directory for visualized images (default: visualized_annotations)'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        choices=['train', 'val', 'test', 'all'],
        help='Which split to visualize (default: train, use "all" for all splits)'
    )
    
    args = parser.parse_args()
    
    process_dataset(
        args.dataset_path,
        args.output,
        args.split
    )


if __name__ == '__main__':
    main()