#!/usr/bin/env python3
"""
Script to find and remove similar images from a folder.
Compares each image with the next 1-4 images (sorted by name) and removes duplicates.
"""

import os
import sys
from pathlib import Path
from PIL import Image
import imagehash
import shutil

def get_image_files(folder_path):
    """Get all image files from the folder, sorted by name."""
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    image_files = []
    
    for file in Path(folder_path).iterdir():
        if file.is_file() and file.suffix.lower() in supported_formats:
            image_files.append(file)
    
    # Sort by name
    return sorted(image_files, key=lambda x: x.name)

def are_images_similar(img_path1, img_path2, threshold=5):
    """
    Check if two images are similar using perceptual hashing.
    Lower threshold = more strict (images must be more similar)
    Typical threshold: 0-5 for very similar images
    """
    try:
        img1 = Image.open(img_path1)
        img2 = Image.open(img_path2)
        
        # Calculate perceptual hashes
        hash1 = imagehash.average_hash(img1)
        hash2 = imagehash.average_hash(img2)
        
        # Calculate difference
        diff = hash1 - hash2
        
        return diff <= threshold
    except Exception as e:
        print(f"Error comparing {img_path1.name} and {img_path2.name}: {e}")
        return False

def remove_similar_images(folder_path, depth=4, threshold=5, dry_run=False):
    """
    Remove similar images from a folder.
    
    Args:
        folder_path: Path to folder containing images
        depth: Number of next images to compare with (1-4)
        threshold: Similarity threshold (0-5, lower = more strict)
        dry_run: If True, only print what would be deleted without actually deleting
    """
    # Get all image files sorted by name
    image_files = get_image_files(folder_path)
    
    if not image_files:
        print("No image files found in the folder.")
        return
    
    print(f"Found {len(image_files)} images in the folder.")
    print(f"Comparing each image with next {depth} images (threshold: {threshold})")
    print("-" * 60)
    
    # Track which images to delete
    to_delete = set()
    
    # Compare each image with the next 1-depth images
    for i, current_img in enumerate(image_files):
        if current_img in to_delete:
            continue  # Skip if already marked for deletion
        
        # Compare with next depth images
        for j in range(1, depth + 1):
            if i + j >= len(image_files):
                break  # No more images to compare
            
            next_img = image_files[i + j]
            
            if next_img in to_delete:
                continue  # Skip if already marked for deletion
            
            # Check if images are similar
            if are_images_similar(current_img, next_img, threshold):
                print(f"✓ Similar: {current_img.name} ≈ {next_img.name}")
                to_delete.add(next_img)  # Mark the second one for deletion
    
    # Delete or report
    print("\n" + "=" * 60)
    if to_delete:
        print(f"\nFound {len(to_delete)} similar images to remove:")
        for img in sorted(to_delete, key=lambda x: x.name):
            print(f"  - {img.name}")
        
        if dry_run:
            print("\n[DRY RUN] No files were deleted.")
        else:
            print("\nDeleting files...")
            for img in to_delete:
                try:
                    img.unlink()
                    print(f"  ✓ Deleted: {img.name}")
                except Exception as e:
                    print(f"  ✗ Error deleting {img.name}: {e}")
            
            print(f"\n✓ Successfully removed {len(to_delete)} similar images.")
            print(f"✓ Kept {len(image_files) - len(to_delete)} unique images.")
    else:
        print("\n✓ No similar images found.")

def main():
    """Main function with argument parsing."""
    if len(sys.argv) < 2:
        print("Usage: python remove_similar_images.py <folder_path> [depth] [threshold] [--dry-run]")
        print("\nArguments:")
        print("  folder_path : Path to folder containing images")
        print("  depth       : Number of next images to compare (1-4, default: 4)")
        print("  threshold   : Similarity threshold (0-10, default: 5, lower = stricter)")
        print("  --dry-run   : Preview what would be deleted without actually deleting")
        print("\nExample:")
        print("  python remove_similar_images.py /path/to/images 4 5 --dry-run")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    threshold = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    dry_run = '--dry-run' in sys.argv
    
    # Validate inputs
    if not os.path.isdir(folder_path):
        print(f"Error: '{folder_path}' is not a valid directory.")
        sys.exit(1)
    
    if not (1 <= depth <= 4):
        print("Error: depth must be between 1 and 4")
        sys.exit(1)
    
    if not (0 <= threshold <= 10):
        print("Warning: threshold should typically be between 0 and 10")
    
    # Run the removal
    remove_similar_images(folder_path, depth, threshold, dry_run)

if __name__ == "__main__":
    main()