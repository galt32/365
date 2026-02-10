#!/usr/bin/env python3
"""
Resize all images in a folder so that the smallest side is 640 pixels.
Maintains aspect ratio and saves resized images.
"""

import os
from pathlib import Path
from PIL import Image
import argparse


def resize_image(image_path, output_path, target_size=640):
    """
    Resize image so that the smallest side equals target_size.

    Args:
        image_path: Path to input image
        output_path: Path to save resized image
        target_size: Target size for the smallest dimension (default: 640)
    """
    try:
        img = Image.open(image_path)

        # Get current dimensions
        width, height = img.size

        # Calculate new dimensions
        if width < height:
            new_width = target_size
            new_height = int((target_size / width) * height)
        else:
            new_height = target_size
            new_width = int((target_size / height) * width)

        # Resize image with high-quality resampling
        resized_img = img.resize((new_width, new_height), Image.LANCZOS)

        # Save with original format
        resized_img.save(output_path, quality=95)
        print(f"Resized: {image_path.name} ({width}x{height}) -> ({new_width}x{new_height})")

    except Exception as e:
        print(f"Error processing {image_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Resize all images in a folder so smallest side is 640px'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Input directory containing images'
    )
    parser.add_argument(
        '-o', '--output_dir',
        type=str,
        default=None,
        help='Output directory (default: input_dir/resized)'
    )
    parser.add_argument(
        '-s', '--size',
        type=int,
        default=640,
        help='Target size for smallest dimension (default: 640)'
    )
    parser.add_argument(
        '--inplace',
        action='store_true',
        help='Resize images in place (overwrite originals)'
    )

    args = parser.parse_args()

    # Setup paths
    input_dir = Path(args.input_dir)

    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist")
        return

    if args.inplace:
        output_dir = input_dir
    elif args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = input_dir / 'resized'

    # Create output directory if needed
    if not args.inplace:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Supported image extensions
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    # Find and process all images
    image_files = [
        f for f in input_dir.iterdir() 
        if f.is_file() and f.suffix.lower() in extensions
    ]

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")
    print(f"Target size: {args.size}px (smallest side)")
    print(f"Output directory: {output_dir}")
    print("-" * 50)

    for image_file in image_files:
        output_path = output_dir / image_file.name
        resize_image(image_file, output_path, args.size)

    print("-" * 50)
    print(f"Done! Processed {len(image_files)} images")


if __name__ == '__main__':
    main()
