"""
Batch Video Processor with Product Cropping
============================================
Processes all videos from a folder and saves cropped products:
1. Random frames (4 frames: beginning, center, end, random) -> folder A
2. Good frames (up to 2 frames) -> folder B
Frames between categories don't overlap.
"""

import cv2
import numpy as np
import json
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from datetime import datetime
import random


# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Model settings
    "model_path": "fridge_detection/yolov11s_augmented/weights/best.pt",
    
    # Detection thresholds
    "refrigerator_conf_threshold": 0.6,
    "shelf_conf_threshold": 0.3,
    "product_conf_threshold": 0.3,
    
    # Class IDs
    "refrigerator_class_id": 0,
    "shelf_class_id": 1,
    "product_class_id": 2,
    
    # Shelf filtering (IOU-based NMS)
    "shelf_iou_threshold": 0.9,
    
    # Frame quality thresholds
    "min_frame_score": 1.0,
    "min_shelves_required": 2,
    
    # Scoring weights
    "fridge_conf_weight": 1.0,
    "shelf_count_weight": 0.1,
    "product_count_weight": 0.05,
    
    # Output settings
    "output_dir": "detection_outputs",
    "random_frames_dir": "random_frames_products",
    "good_frames_dir": "good_frames_products",
    
    # Processing settings
    "max_good_frames": 2,
    "num_random_frames": 4,
}


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class BBox:
    """Bounding box with class info"""
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    confidence: float
    
    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2
    
    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def to_dict(self) -> Dict:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "center_x": round(self.center_x, 2),
            "center_y": round(self.center_y, 2),
            "confidence": round(self.confidence, 4),
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def calculate_iou(box1: BBox, box2: BBox) -> float:
    """Calculate Intersection over Union between two bounding boxes"""
    x1 = max(box1.x1, box2.x1)
    y1 = max(box1.y1, box2.y1)
    x2 = min(box1.x2, box2.x2)
    y2 = min(box1.y2, box2.y2)
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = box1.area + box2.area - intersection
    
    if union <= 0:
        return 0.0
    return intersection / union


def filter_overlapping_shelves(shelves: List[BBox], iou_threshold: float) -> List[BBox]:
    """Filter overlapping shelves using IOU threshold"""
    if len(shelves) <= 1:
        return shelves
    
    sorted_shelves = sorted(shelves, key=lambda s: s.confidence, reverse=True)
    filtered = []
    
    for shelf in sorted_shelves:
        is_duplicate = False
        for selected in filtered:
            if calculate_iou(shelf, selected) > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            filtered.append(shelf)
    
    return filtered


def calculate_frame_score(
    fridges: List[BBox],
    shelves: List[BBox],
    products: List[BBox],
    config: dict
) -> float:
    """Calculate frame quality score"""
    if not fridges:
        return 0.0
    
    max_fridge_conf = max(f.confidence for f in fridges)
    
    return (
        max_fridge_conf * config["fridge_conf_weight"] +
        len(shelves) * config["shelf_count_weight"] +
        len(products) * config["product_count_weight"]
    )


def get_device():
    """Get the best available device (MPS > CPU)"""
    if torch.backends.mps.is_available():
        print("✅ Using MPS (Metal Performance Shaders) device")
        return "mps"
    else:
        print("⚠️ MPS not available, using CPU")
        return "cpu"


def select_random_frames(total_frames: int, num_frames: int = 4) -> List[int]:
    """
    Select random frames based on num_frames:
    - 2 frames: beginning + end
    - 3 frames: beginning + center + end
    - 4 frames: beginning + center + end + random
    Returns sorted list of frame indices.
    """
    if total_frames < num_frames:
        # If video is too short, just sample evenly
        return list(range(0, total_frames, max(1, total_frames // num_frames)))[:num_frames]
    
    frames = []
    
    if num_frames >= 1:
        # Beginning (first 10%)
        beginning_range = max(1, total_frames // 10)
        frames.append(random.randint(0, beginning_range))
    
    if num_frames >= 3:
        # Center (middle 10%)
        center = total_frames // 2
        center_range = max(1, total_frames // 20)
        frames.append(random.randint(center - center_range, center + center_range))
    
    if num_frames >= 2:
        # End (last 10%)
        end_range = max(1, total_frames // 10)
        frames.append(random.randint(total_frames - end_range - 1, total_frames - 1))
    
    if num_frames >= 4:
        # One more random (anywhere not already selected)
        remaining = list(set(range(total_frames)) - set(frames))
        if remaining:
            frames.append(random.choice(remaining))
    
    return sorted(frames)


def crop_and_save_products(
    frame: np.ndarray,
    products: List[BBox],
    output_dir: Path,
    video_name: str,
    frame_idx: int,
    frame_type: str
):
    """
    Crop products from frame and save them.
    
    Args:
        frame: Original video frame
        products: List of product bounding boxes
        output_dir: Directory to save crops
        video_name: Name of the video file
        frame_idx: Frame index
        frame_type: "random" or "good"
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for prod_idx, product in enumerate(products):
        # Ensure coordinates are within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(product.x1, w))
        y1 = max(0, min(product.y1, h))
        x2 = max(0, min(product.x2, w))
        y2 = max(0, min(product.y2, h))
        
        # Skip if invalid bbox
        if x2 <= x1 or y2 <= y1:
            continue
        
        # Crop product
        crop = frame[y1:y2, x1:x2]
        
        # Create filename
        filename = f"{video_name}_frame{frame_idx:06d}_{frame_type}_prod{prod_idx:03d}_conf{product.confidence:.2f}.jpg"
        filepath = output_dir / filename
        
        # Save crop
        cv2.imwrite(str(filepath), crop)
    
    if products:
        print(f"      💾 Saved {len(products)} products from frame {frame_idx} ({frame_type})")


# ============================================================================
# BATCH VIDEO PROCESSOR
# ============================================================================

class BatchVideoProcessor:
    """
    Process multiple videos and save cropped products from:
    1. Random frames (4 frames)
    2. Good frames (up to 2 frames)
    """
    
    def __init__(self, config: dict = None):
        """Initialize the processor"""
        self.config = config or CONFIG.copy()
        
        # Determine device
        self.device = get_device()
        
        # Load model
        self.model = None
        self._load_model()
        
        # Create output directories
        self.output_dir = Path(self.config["output_dir"])
        self.random_dir = self.output_dir / self.config["random_frames_dir"]
        self.good_dir = self.output_dir / self.config["good_frames_dir"]
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_dir.mkdir(parents=True, exist_ok=True)
        self.good_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ BatchVideoProcessor initialized")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Random frames dir: {self.random_dir}")
        print(f"   Good frames dir: {self.good_dir}")
        print(f"   Device: {self.device}")
    
    def _load_model(self):
        """Load YOLO model"""
        from ultralytics import YOLO
        
        model_path = self.config["model_path"]
        print(f"📦 Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Move model to device
        self.model.to(self.device)
        
        print(f"✅ Model loaded successfully on {self.device}")
    
    def _run_detection(self, frame: np.ndarray) -> List[BBox]:
        """Run YOLO detection on a frame"""
        results = self.model.predict(
            frame, 
            conf=0.2, 
            verbose=False,
            device=self.device
        )
        
        boxes = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    
                    boxes.append(BBox(
                        x1=int(x1), y1=int(y1),
                        x2=int(x2), y2=int(y2),
                        class_id=class_id,
                        confidence=conf
                    ))
        
        return boxes
    
    def _process_frame(self, frame: np.ndarray) -> Tuple[List[BBox], float, bool]:
        """
        Process a frame and return products, score, and whether it's a good frame.
        
        Returns:
            (products, frame_score, is_good_frame)
        """
        config = self.config
        
        # Run detection
        detections = self._run_detection(frame)
        
        # Separate by class
        fridges = [d for d in detections 
                   if d.class_id == config["refrigerator_class_id"]
                   and d.confidence >= config["refrigerator_conf_threshold"]]
        
        shelves = [d for d in detections 
                   if d.class_id == config["shelf_class_id"]
                   and d.confidence >= config["shelf_conf_threshold"]]
        
        products = [d for d in detections 
                    if d.class_id == config["product_class_id"]
                    and d.confidence >= config["product_conf_threshold"]]
        
        # Filter shelves
        filtered_shelves = filter_overlapping_shelves(
            shelves, config["shelf_iou_threshold"]
        )
        
        # Calculate frame score
        frame_score = calculate_frame_score(
            fridges, filtered_shelves, products, config
        )
        
        # Check if good frame
        is_good = (
            frame_score >= config["min_frame_score"] and
            len(fridges) > 0 and
            len(filtered_shelves) >= config["min_shelves_required"]
        )
        
        return products, frame_score, is_good
    
    def process_video(self, video_path: Path) -> Dict:
        """
        Process a single video and save cropped products.
        
        Returns:
            Statistics dictionary
        """
        video_name = video_path.stem
        print(f"\n🎬 Processing video: {video_name}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"   ❌ Cannot open video: {video_path}")
            return {"error": "Cannot open video"}
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        print(f"   Total frames: {total_frames}, FPS: {fps}")
        
        # Select random frames
        random_frame_indices = select_random_frames(total_frames, self.config["num_random_frames"])
        print(f"   Random frame indices: {random_frame_indices}")
        
        # Track processed frames and good frames
        used_frames: Set[int] = set(random_frame_indices)
        good_frames_found = []
        good_frames_info = []
        
        # First pass: Process all frames to find good frames
        print(f"   🔍 First pass: Finding good frames...")
        frame_idx = 0
        frame_scores = {}
        
        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip if this is a random frame (to avoid overlap)
            if frame_idx in used_frames:
                frame_idx += 1
                continue
            
            # Process frame
            products, score, is_good = self._process_frame(frame)
            
            if is_good:
                frame_scores[frame_idx] = (score, len(products))
                
                if frame_idx % 100 == 0:
                    print(f"      Progress: {frame_idx}/{total_frames}")
            
            frame_idx += 1
        
        # Select top good frames (up to max_good_frames)
        if frame_scores:
            sorted_good_frames = sorted(
                frame_scores.items(), 
                key=lambda x: (x[1][0], x[1][1]),  # Sort by score, then product count
                reverse=True
            )
            good_frames_found = [f[0] for f in sorted_good_frames[:self.config["max_good_frames"]]]
            print(f"   ✅ Found {len(good_frames_found)} good frames: {good_frames_found}")
        else:
            print(f"   ⚠️ No good frames found")
        
        # Reset video capture
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Second pass: Process and save crops
        print(f"   💾 Second pass: Saving product crops...")
        
        # Process random frames
        print(f"   📸 Processing random frames...")
        for frame_idx in random_frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            products, score, _ = self._process_frame(frame)
            
            if products:
                crop_and_save_products(
                    frame, products, self.random_dir,
                    video_name, frame_idx, "random"
                )
        
        # Process good frames
        if good_frames_found:
            print(f"   ⭐ Processing good frames...")
            for frame_idx in good_frames_found:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    continue
                
                products, score, _ = self._process_frame(frame)
                
                if products:
                    crop_and_save_products(
                        frame, products, self.good_dir,
                        video_name, frame_idx, "good"
                    )
                    good_frames_info.append({
                        "frame_idx": frame_idx,
                        "score": round(score, 2),
                        "product_count": len(products)
                    })
        
        cap.release()
        
        # Create statistics
        stats = {
            "video_name": video_name,
            "video_path": str(video_path),
            "total_frames": total_frames,
            "fps": fps,
            "random_frames": random_frame_indices,
            "good_frames": good_frames_info,
            "timestamp": datetime.now().isoformat()
        }
        
        # Save video stats
        stats_path = self.output_dir / f"{video_name}_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"   ✅ Video processed: {video_name}")
        print(f"      Random frames processed: {len(random_frame_indices)}")
        print(f"      Good frames processed: {len(good_frames_found)}")
        
        return stats
    
    def process_folder(self, folder_path: str, filename_filter: str = "door") -> List[Dict]:
        """
        Process all videos in a folder and subfolders.
        
        Args:
            folder_path: Path to folder containing videos
            filename_filter: Only process videos containing this string (default: "door")
            
        Returns:
            List of statistics for each video
        """
        folder = Path(folder_path)
        
        if not folder.exists():
            raise ValueError(f"Folder does not exist: {folder_path}")
        
        # Find all video files recursively in all subfolders
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']
        all_video_files = []
        for ext in video_extensions:
            all_video_files.extend(folder.rglob(f"*{ext}"))  # rglob for recursive search
        
        # Filter videos by filename (only those containing the filter string)
        video_files = [v for v in all_video_files if filename_filter.lower() in v.name.lower()]
        
        if not video_files:
            print(f"❌ No video files with '{filename_filter}' found in: {folder_path}")
            print(f"   Searched {len(all_video_files)} total videos in all subfolders")
            return []
        
        print(f"📁 Found {len(all_video_files)} total videos in all subfolders")
        print(f"🎯 Filtered to {len(video_files)} videos containing '{filename_filter}'")
        
        print(f"\n🎯 Found {len(video_files)} videos to process")
        print(f"=" * 70)
        
        all_stats = []
        
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")
            print("-" * 70)
            
            try:
                stats = self.process_video(video_path)
                all_stats.append(stats)
            except Exception as e:
                print(f"   ❌ Error processing {video_path.name}: {e}")
                all_stats.append({
                    "video_name": video_path.stem,
                    "error": str(e)
                })
        
        # Save overall summary
        summary = {
            "total_videos": len(video_files),
            "processed_videos": len([s for s in all_stats if "error" not in s]),
            "failed_videos": len([s for s in all_stats if "error" in s]),
            "filename_filter": filename_filter,
            "videos": all_stats,
            "timestamp": datetime.now().isoformat()
        }
        
        summary_path = self.output_dir / "batch_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n" + "=" * 70)
        print(f"🎉 Batch processing complete!")
        print(f"   Total videos: {len(video_files)}")
        print(f"   Processed: {summary['processed_videos']}")
        print(f"   Failed: {summary['failed_videos']}")
        print(f"   Random frames products: {self.random_dir}")
        print(f"   Good frames products: {self.good_dir}")
        print(f"   Summary: {summary_path}")
        
        return all_stats


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # ========== CONFIGURATION ==========
    VIDEOS_FOLDER = "/Users/ng/Downloads/user-download/"  # Folder containing videos (searches all subfolders)
    MODEL_PATH = "best.pt"
    OUTPUT_DIR = "detection_outputs"
    FILENAME_FILTER = "door"  # Only process videos with "door" in filename (case-insensitive)
    
    # Custom config
    config = CONFIG.copy()
    config["model_path"] = MODEL_PATH
    config["output_dir"] = OUTPUT_DIR
    config["shelf_iou_threshold"] = 0.9
    config["min_frame_score"] = 1.0
    config["min_shelves_required"] = 3
    config["max_good_frames"] = 1
    config["num_random_frames"] = 2  # Change to 2 for only beginning and end frames
    
    # Create processor and process all videos with filter
    processor = BatchVideoProcessor(config=config)
    stats = processor.process_folder(VIDEOS_FOLDER, filename_filter=FILENAME_FILTER)