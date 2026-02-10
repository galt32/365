"""
SAM2 Goods Tracker
==================
Track moving goods (excluding hands) in a video using SAM2.

Just change VIDEO_PATH below and run:
    python sam2_tracker.py

Output:
    - output_tracked.mp4 (video with tracked goods)
    - tracking_coordinates.json (center coordinates for each frame)
"""

import os
import sys
import json
import subprocess
from pathlib import Path

# ============================================================
#                    CONFIGURATION
# ============================================================

VIDEO_PATH = "/Users/ng/Downloads/videos/45/camera_top_2025-11-27_16-18-58.mp4"  # <-- CHANGE THIS

OUTPUT_VIDEO = "output_tracked.mp4"
OUTPUT_COORDS = "tracking_coordinates.json"

# ============================================================


# def get_device():
#     """Get best available device: CUDA > MPS > CPU."""
#     import torch
    
#     if torch.cuda.is_available():
#         print("Using CUDA (NVIDIA GPU)")
#         return "cuda"
#     elif torch.backends.mps.is_available():
#         print("Using MPS (Apple Silicon GPU)")
#         return "mps"
#     else:
#         print("Using CPU")
#         return "cpu"
def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    # Force CPU even if MPS available
    print("Using CPU (MPS disabled for compatibility)")
    return "cpu"

def setup_environment():
    """Install all required packages."""
    print("Installing dependencies...")
    packages = [
        "opencv-python",
        "numpy", 
        "torch",
        "torchvision",
        "matplotlib",
        "pillow",
        "hydra-core>=1.3.2",
        "iopath>=0.1.10",
    ]
    for pkg in packages:
        subprocess.run([
            sys.executable, "-m", "pip", "install", pkg, 
            "--break-system-packages", "-q"
        ], check=False, capture_output=True)


def setup_sam2():
    """Clone and install SAM2."""
    sam2_path = Path("./segment-anything-2")
    
    if not sam2_path.exists():
        print("Cloning SAM2...")
        subprocess.run([
            "git", "clone", 
            "https://github.com/facebookresearch/sam2.git",
            str(sam2_path)
        ], check=True)
    
    print("Installing SAM2...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-e", str(sam2_path),
        "--break-system-packages", "-q"
    ], check=False, capture_output=True)
    
    # Download checkpoint
    checkpoint_dir = sam2_path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_file = checkpoint_dir / "sam2.1_hiera_small.pt"
    
    if not checkpoint_file.exists():
        print("Downloading SAM2 checkpoint (~150MB)...")
        url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
        subprocess.run(["wget", "-q", url, "-O", str(checkpoint_file)], check=True)
    
    return sam2_path, checkpoint_file


# Install dependencies first
setup_environment()

import numpy as np
import cv2
import torch
from collections import defaultdict


class GoodsTracker:
    """Main tracker class combining motion detection, hand filtering, and SAM2."""
    
    def __init__(self, device="cpu"):
        self.device = device
        self.sam2_predictor = None
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=150, varThreshold=50, detectShadows=False
        )
        self.tracked_objects = {}
        self.next_id = 0
        self.colors = {}
        
        # Skin color range for hand detection (HSV)
        self.skin_lower = np.array([0, 20, 70], dtype=np.uint8)
        self.skin_upper = np.array([20, 255, 255], dtype=np.uint8)
        
    def init_sam2(self, sam2_path, checkpoint_path):
        """Initialize SAM2 model."""
        try:
            sys.path.insert(0, str(sam2_path))
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            
            print(f"Loading SAM2 on {self.device}...")
            
            # For MPS, we might need to handle some operations on CPU
            model = build_sam2(
                "configs/sam2.1/sam2.1_hiera_s.yaml",
                str(checkpoint_path),
                device=self.device
            )
            self.sam2_predictor = SAM2ImagePredictor(model)
            print("SAM2 loaded successfully!")
            
        except Exception as e:
            print(f"SAM2 initialization failed: {e}")
            print("Using fallback segmentation method.")
            self.sam2_predictor = None
    
    def detect_motion(self, frame):
        """Detect moving regions using background subtraction."""
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 500 < area < 80000:
                x, y, w, h = cv2.boundingRect(cnt)
                regions.append({
                    'bbox': (x, y, w, h),
                    'contour': cnt,
                    'center': (x + w // 2, y + h // 2)
                })
        
        return regions, fg_mask
    
    def is_hand(self, frame, bbox):
        """Check if region is likely a hand based on skin color."""
        x, y, w, h = bbox
        
        h_frame, w_frame = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w = min(w, w_frame - x)
        h = min(h, h_frame - y)
        
        if w <= 0 or h <= 0:
            return False
            
        roi = frame[y:y+h, x:x+w]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        skin_mask = cv2.inRange(hsv, self.skin_lower, self.skin_upper)
        skin_ratio = np.sum(skin_mask > 0) / (w * h + 1e-6)
        
        return skin_ratio > 0.35
    
    def segment_object(self, frame, bbox):
        """Segment object using SAM2 or fallback method."""
        x, y, w, h = bbox
        
        if self.sam2_predictor is not None:
            try:
                self.sam2_predictor.set_image(frame)
                
                point = np.array([[x + w // 2, y + h // 2]])
                box = np.array([x, y, x + w, y + h])
                
                masks, scores, _ = self.sam2_predictor.predict(
                    point_coords=point,
                    point_labels=np.array([1]),
                    box=box,
                    multimask_output=True
                )
                
                best_mask = masks[np.argmax(scores)]
                return (best_mask * 255).astype(np.uint8)
                
            except Exception as e:
                pass
        
        return self._grabcut_segment(frame, bbox)
    
    def _grabcut_segment(self, frame, bbox):
        """Fallback segmentation using GrabCut."""
        x, y, w, h = bbox
        h_frame, w_frame = frame.shape[:2]
        
        x, y = max(1, x), max(1, y)
        w = min(w, w_frame - x - 1)
        h = min(h, h_frame - y - 1)
        
        if w <= 2 or h <= 2:
            return np.zeros((h_frame, w_frame), dtype=np.uint8)
        
        mask = np.zeros(frame.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(frame, mask, (x, y, w, h), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            result_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
        except:
            result_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            result_mask[y:y+h, x:x+w] = 255
        
        return result_mask
    
    def track_and_update(self, regions, masks):
        """Track objects across frames using IoU matching."""
        new_tracked = {}
        matched = set()
        
        for obj_id, obj_info in self.tracked_objects.items():
            best_match = None
            best_iou = 0.25
            
            for i, region in enumerate(regions):
                if i in matched:
                    continue
                iou = self._compute_iou(obj_info['bbox'], region['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_match = i
            
            if best_match is not None:
                matched.add(best_match)
                new_tracked[obj_id] = {
                    'bbox': regions[best_match]['bbox'],
                    'center': regions[best_match]['center'],
                    'mask': masks.get(best_match),
                    'age': obj_info['age'] + 1
                }
        
        for i, region in enumerate(regions):
            if i not in matched:
                new_tracked[self.next_id] = {
                    'bbox': region['bbox'],
                    'center': region['center'],
                    'mask': masks.get(i),
                    'age': 1
                }
                self.next_id += 1
        
        self.tracked_objects = new_tracked
        return self.tracked_objects
    
    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        inter = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - inter
        
        return inter / union if union > 0 else 0
    
    def get_mask_center(self, mask):
        """Get centroid of segmentation mask."""
        if mask is None or mask.sum() == 0:
            return None
        
        moments = cv2.moments(mask)
        if moments['m00'] == 0:
            return None
        
        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])
        return (cx, cy)
    
    def visualize(self, frame, tracked_objects):
        """Draw tracking visualization on frame."""
        vis = frame.copy()
        
        for obj_id, info in tracked_objects.items():
            if obj_id not in self.colors:
                self.colors[obj_id] = tuple(map(int, np.random.randint(100, 255, 3)))
            color = self.colors[obj_id]
            
            bbox = info['bbox']
            center = info['center']
            mask = info.get('mask')
            
            if mask is not None and mask.sum() > 0:
                overlay = np.zeros_like(frame)
                overlay[mask > 0] = color
                vis = cv2.addWeighted(vis, 1, overlay, 0.4, 0)
                
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, color, 2)
            
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            
            cv2.circle(vis, center, 6, color, -1)
            cv2.circle(vis, center, 8, (255, 255, 255), 2)
            
            label = f"Goods #{obj_id}"
            cv2.putText(vis, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(vis, f"({center[0]},{center[1]})", (x, y + h + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return vis


def process_video(video_path, output_video, output_coords):
    """Main processing function."""
    
    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        print("Please update VIDEO_PATH at the top of the script.")
        return False
    
    # Get best device
    device = get_device()
    
    # Initialize tracker
    tracker = GoodsTracker(device=device)
    
    # Setup SAM2
    try:
        sam2_path, checkpoint = setup_sam2()
        tracker.init_sam2(sam2_path, checkpoint)
    except Exception as e:
        print(f"SAM2 setup failed: {e}")
        print("Continuing with fallback segmentation...")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\nVideo: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    # Setup writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Storage
    all_coords = defaultdict(list)
    frame_num = 0
    
    # Warm up background model
    print("Initializing background model...")
    for _ in range(min(20, total_frames // 5)):
        ret, frame = cap.read()
        if ret:
            tracker.detect_motion(frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_num = 0
    
    print("Processing video...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect motion
        regions, _ = tracker.detect_motion(frame)
        
        # Filter out hands
        goods_regions = [r for r in regions if not tracker.is_hand(frame, r['bbox'])]
        
        # Segment each goods item
        masks = {}
        for i, region in enumerate(goods_regions):
            mask = tracker.segment_object(frame, region['bbox'])
            masks[i] = mask
            
            mask_center = tracker.get_mask_center(mask)
            if mask_center:
                region['center'] = mask_center
        
        # Track objects
        tracked = tracker.track_and_update(goods_regions, masks)
        
        # Store coordinates
        for obj_id, info in tracked.items():
            mask_center = tracker.get_mask_center(info.get('mask'))
            all_coords[f"goods_{obj_id}"].append({
                'frame': frame_num,
                'center': list(mask_center if mask_center else info['center']),
                'bbox': list(info['bbox'])
            })
        
        # Visualize and write
        vis_frame = tracker.visualize(frame, tracked)
        
        cv2.putText(vis_frame, f"Frame: {frame_num}", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Goods: {len(tracked)}", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        writer.write(vis_frame)
        
        if frame_num % 50 == 0:
            pct = 100 * frame_num / max(1, total_frames)
            print(f"  Frame {frame_num}/{total_frames} ({pct:.1f}%)")
        
        frame_num += 1
    
    cap.release()
    writer.release()
    
    # Save coordinates
    output_data = {
        'video_info': {
            'source': video_path,
            'resolution': f"{width}x{height}",
            'fps': fps,
            'total_frames': total_frames
        },
        'tracked_objects': dict(all_coords)
    }
    
    with open(output_coords, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n{'='*50}")
    print("Done!")
    print(f"  Output video: {output_video}")
    print(f"  Coordinates:  {output_coords}")
    print(f"  Objects tracked: {len(all_coords)}")
    print(f"{'='*50}")
    
    return True


# ============================================================
#                         RUN
# ============================================================

if __name__ == "__main__":
    print("="*50)
    print("SAM2 Goods Tracker")
    print("="*50)
    
    process_video(VIDEO_PATH, OUTPUT_VIDEO, OUTPUT_COORDS)