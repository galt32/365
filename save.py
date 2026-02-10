#!/usr/bin/env python3
"""
Script to collect all images from subfolders into a single folder.
"""

import os
import shutil
from pathlib import Path

# Configuration
SOURCE_DIR = "extracted_frames"  # Current directory - change this to your source folder
OUTPUT_DIR = "all_images"  # Folder where all images will be saved
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp', '.svg', '.ico'}

def collect_images(source_dir, output_dir):
    """
    Collect all images from source directory and its subfolders into output directory.
    
    Args:
        source_dir: Path to search for images
        output_dir: Path where images will be copied
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Counter for files
    copied_count = 0
    
    # Walk through all directories and subdirectories
    for root, dirs, files in os.walk(source_dir):
        # Skip the output directory itself
        if os.path.abspath(root) == os.path.abspath(output_dir):
            continue
            
        for file in files:
            # Check if file is an image
            file_extension = Path(file).suffix.lower()
            if file_extension in IMAGE_EXTENSIONS:
                source_path = os.path.join(root, file)
                
                # Handle duplicate filenames by adding a number
                destination_path = os.path.join(output_dir, file)
                counter = 1
                base_name = Path(file).stem
                extension = Path(file).suffix
                
                while os.path.exists(destination_path):
                    new_name = f"{base_name}_{counter}{extension}"
                    destination_path = os.path.join(output_dir, new_name)
                    counter += 1
                
                # Copy the file
                shutil.copy2(source_path, destination_path)
                copied_count += 1
                print(f"Copied: {source_path} -> {destination_path}")
    
    print(f"\nTotal images copied: {copied_count}")
    print(f"All images saved to: {os.path.abspath(output_dir)}")

if __name__ == "__main__":
    print("Starting image collection...")
    print(f"Source directory: {os.path.abspath(SOURCE_DIR)}")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")
    print("-" * 50)
    
    collect_images(SOURCE_DIR, OUTPUT_DIR)