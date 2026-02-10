#!/usr/bin/env python3
"""
Script to:
1. Unzip all .zip files in a folder
2. Extract only files containing 'door' in their name
3. Split extracted .mp4 videos into frames (every 30th frame)
4. Delete the extracted files (keep archives)
"""

import os
import zipfile
import cv2
from pathlib import Path
import shutil


def extract_door_files_from_zip(zip_path, extract_to):
    """
    Extract only files containing 'door' in their name from a zip archive.
    
    Args:
        zip_path: Path to the zip file
        extract_to: Directory to extract files to
    
    Returns:
        List of extracted file paths
    """
    extracted_files = []
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get all file names in the archive
            all_files = zip_ref.namelist()
            
            # Filter files containing 'door' in the name
            door_files = [f for f in all_files if 'door' in f.lower()]
            
            print(f"\nProcessing: {os.path.basename(zip_path)}")
            print(f"  Found {len(door_files)} files with 'door' in name")
            
            # Extract filtered files
            for file in door_files:
                try:
                    zip_ref.extract(file, extract_to)
                    extracted_path = os.path.join(extract_to, file)
                    extracted_files.append(extracted_path)
                    print(f"  Extracted: {file}")
                except Exception as e:
                    print(f"  Error extracting {file}: {e}")
    
    except Exception as e:
        print(f"Error processing {zip_path}: {e}")
    
    return extracted_files


def extract_frames_from_video(video_path, frame_gap=60):
    """
    Extract frames from a video file with specified frame gap.
    
    Args:
        video_path: Path to the video file
        frame_gap: Extract every Nth frame (default: 30)
    
    Returns:
        Number of frames extracted
    """
    video_name = Path(video_path).stem
    output_dir = os.path.dirname(video_path)
    
    print(f"\n  Processing video: {os.path.basename(video_path)}")
    print(f"  Saving frames to: {output_dir}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"  Error: Could not open video {video_path}")
        return 0
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Save every Nth frame
        if frame_count % frame_gap == 0:
            # Name format: videoname_frame_000000.jpg
            frame_filename = os.path.join(output_dir, f"{video_name}_frame_{frame_count:06d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    
    print(f"  Extracted {saved_count} frames from {frame_count} total frames")
    
    return saved_count


def process_folder(folder_path):
    """
    Main function to process all zip files in a folder.
    
    Args:
        folder_path: Path to the folder containing zip files
    """
    folder_path = os.path.abspath(folder_path)
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist")
        return
    
    # Find all zip files
    zip_files = [f for f in os.listdir(folder_path) if f.endswith('.zip')]
    
    if not zip_files:
        print(f"No .zip files found in '{folder_path}'")
        return
    
    print(f"Found {len(zip_files)} zip file(s) in '{folder_path}'")
    
    all_extracted_files = []
    
    # Process each zip file
    for zip_file in zip_files:
        zip_path = os.path.join(folder_path, zip_file)
        extracted_files = extract_door_files_from_zip(zip_path, folder_path)
        all_extracted_files.extend(extracted_files)
    
    # Process all extracted MP4 files
    print("\n" + "="*50)
    print("Processing MP4 files...")
    print("="*50)
    
    mp4_files = [f for f in all_extracted_files if f.lower().endswith('.mp4')]
    
    if mp4_files:
        print(f"\nFound {len(mp4_files)} MP4 file(s) to process")
        
        for mp4_file in mp4_files:
            extract_frames_from_video(mp4_file, frame_gap=10)
    else:
        print("\nNo MP4 files found in extracted files")
    
    # Delete extracted files (but keep archives)
    print("\n" + "="*50)
    print("Cleaning up extracted files...")
    print("="*50)
    
    for file_path in all_extracted_files:
        try:
            if os.path.isfile(file_path):
                os.remove(file_path)
                print(f"Deleted: {file_path}")
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
                print(f"Deleted directory: {file_path}")
        except Exception as e:
            print(f"Error deleting {file_path}: {e}")
    
    print("\n" + "="*50)
    print("Processing complete!")
    print("="*50)
    print(f"Archives kept: {len(zip_files)}")
    print(f"Extracted files cleaned up: {len(all_extracted_files)}")


if __name__ == "__main__":
    import sys
    
    # Get folder path from command line argument or use current directory
    # if len(sys.argv) > 1:
    #     folder = sys.argv[1]
    # else:
    #     folder = input("Enter folder path (or press Enter for current directory): ").strip()
    #     if not folder:
    #         folder = "."
    folder = "/Users/ng/Downloads/365v2/"
    process_folder(folder)
    
    #process_folder(folder)