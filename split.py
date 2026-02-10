#!/usr/bin/env python3
"""
Script to extract frames from videos where the video filename contains the door (folder) name.
Saves every 5th frame to an output directory.
"""

import os
import cv2
from pathlib import Path

# Configuration
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
FRAME_GAP = 60  # Save every 5th frame
OUTPUT_BASE_DIR = "extracted_frames"  # Base directory for output frames


def get_video_files(root_dir):
    """Recursively find all video files in subdirectories."""
    video_files = []
    root_path = Path(root_dir)
    
    for path in root_path.rglob('*'):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            video_files.append(path)
    
    return video_files


def check_door_name_in_video(video_path):
    """
    Check if the video filename contains the parent folder (door) name.
    Returns the door name if found, None otherwise.
    """
    video_name = video_path.stem.lower()  # Filename without extension
    parent_folder = video_path.parent.name.lower()  # Immediate parent folder name
    
    if parent_folder in video_name:
        return video_path.parent.name  # Return original case
    
    return None


def extract_frames(video_path, output_dir, frame_gap=5):
    """
    Extract frames from a video with the specified gap.
    
    Args:
        video_path: Path to the video file
        output_dir: Directory to save extracted frames
        frame_gap: Save every nth frame (default: 5)
    
    Returns:
        Number of frames saved
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"  Error: Could not open video {video_path}")
        return 0
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    frame_count = 0
    saved_count = 0
    video_name = video_path.stem
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Save every nth frame (starting from frame 0)
        if frame_count % frame_gap == 0:
            frame_filename = f"{video_name}_frame_{frame_count:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    
    return saved_count


def main(root_directory="."):
    """
    Main function to process all videos in subdirectories.
    
    Args:
        root_directory: Root directory to search for videos (default: current directory)
    """
    print(f"Scanning for videos in: {os.path.abspath(root_directory)}")
    print(f"Frame gap: {FRAME_GAP} (saving every {FRAME_GAP}th frame)")
    print("-" * 60)
    
    # Find all video files
    video_files = get_video_files(root_directory)
    print(f"Found {len(video_files)} video file(s)\n")
    
    processed_count = 0
    total_frames_saved = 0
    
    for video_path in video_files:
        door_name = check_door_name_in_video(video_path)
        
        if door_name:
            print(f"Processing: {video_path}")
            print(f"  Door name '{door_name}' found in video filename")
            
            # Create output directory structure
            # Output: extracted_frames/door_name/video_name/
            output_dir = os.path.join(
                OUTPUT_BASE_DIR,
                door_name,
                video_path.stem
            )
            
            frames_saved = extract_frames(video_path, output_dir, FRAME_GAP)
            print(f"  Saved {frames_saved} frames to: {output_dir}\n")
            
            processed_count += 1
            total_frames_saved += frames_saved
        else:
            print(f"Skipping: {video_path}")
            print(f"  Folder name '{video_path.parent.name}' not found in filename\n")
    
    print("-" * 60)
    print(f"Summary:")
    print(f"  Videos processed: {processed_count}")
    print(f"  Total frames saved: {total_frames_saved}")
    print(f"  Output directory: {os.path.abspath(OUTPUT_BASE_DIR)}")


if __name__ == "__main__":
    import sys
    
    # Allow specifying root directory as command line argument
    if len(sys.argv) > 1:
        root_dir = sys.argv[1]
    else:
        root_dir = "/Users/ng/Downloads/videos"
    
    main(root_dir)