"""
Online Shelf Products Detector Service
=======================================
Processes video frames online (sequentially) with YOLO model inference.
Automatically detects good frames and saves JSON immediately.

Features:
- Online frame-by-frame processing (sequential)
- Shelf filtering with IOU threshold (removes duplicate shelves)
- Hierarchical JSON output: Refrigerator -> Shelves -> Products
- Normal (global) and shelf-local coordinates for products
- Frame quality scoring based on confidence formula
- Saves JSON immediately when good frame is detected
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime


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
    "shelf_iou_threshold": 0.9,  # If IOU > this, keep only best shelf
    
    # Frame quality thresholds
    "min_frame_score": 1.0,  # Minimum score to consider frame as "good"
    "min_shelves_required": 2,
    
    # Scoring weights
    "fridge_conf_weight": 1.0,
    "shelf_count_weight": 0.1,
    "product_count_weight": 0.05,
    
    # Coordinate system settings
    "sort_shelves_by_x": True,  # True = shelves are vertical columns
    "reverse_shelf_numbering": False,
    "one_indexed_slots": True,
    "sort_products_top_to_bottom": True,
    
    # Output settings
    "output_dir": "detection_outputs",
    "save_debug_images": False,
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
    """
    Filter overlapping shelves using IOU threshold.
    When IOU > threshold, keep only the shelf with higher confidence.
    """
    if len(shelves) <= 1:
        return shelves
    
    # Sort by confidence (highest first)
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


def calculate_local_coordinates(product: BBox, shelf: BBox) -> Dict:
    """Calculate product coordinates relative to shelf"""
    offset_x = product.center_x - shelf.x1
    offset_y = product.center_y - shelf.y1
    
    shelf_width = max(shelf.width, 1)
    shelf_height = max(shelf.height, 1)
    
    normalized_x = max(0, min(1, offset_x / shelf_width))
    normalized_y = max(0, min(1, offset_y / shelf_height))
    
    return {
        "normalized_x": round(normalized_x, 4),
        "normalized_y": round(normalized_y, 4),
        "offset_x": round(offset_x, 2),
        "offset_y": round(offset_y, 2),
    }


def calculate_frame_score(
    fridges: List[BBox],
    shelves: List[BBox],
    products: List[BBox],
    config: dict
) -> float:
    """
    Calculate frame quality score.
    Score = fridge_conf * weight + shelf_count * weight + product_count * weight
    """
    if not fridges:
        return 0.0
    
    max_fridge_conf = max(f.confidence for f in fridges)
    
    return (
        max_fridge_conf * config["fridge_conf_weight"] +
        len(shelves) * config["shelf_count_weight"] +
        len(products) * config["product_count_weight"]
    )


def is_product_in_shelf(product: BBox, shelf: BBox, config: dict) -> bool:
    """Check if product belongs to a shelf based on overlap"""
    if config.get("sort_shelves_by_x", True):
        overlap_left = max(product.x1, shelf.x1)
        overlap_right = min(product.x2, shelf.x2)
        overlap = max(0, overlap_right - overlap_left)
        
        margin = shelf.height * 0.1
        y_in_range = (product.center_y >= (shelf.y1 - margin) and 
                      product.center_y <= (shelf.y2 + margin))
        return y_in_range and overlap > 0
    else:
        overlap_top = max(product.y1, shelf.y1)
        overlap_bottom = min(product.y2, shelf.y2)
        overlap = max(0, overlap_bottom - overlap_top)
        
        margin = shelf.width * 0.1
        x_in_range = (product.center_x >= (shelf.x1 - margin) and 
                      product.center_x <= (shelf.x2 + margin))
        return x_in_range and overlap > 0


def is_inside_bbox(inner: BBox, outer: BBox, margin: float = 0.1) -> bool:
    """Check if inner bbox is mostly inside outer bbox"""
    margin_x = outer.width * margin
    margin_y = outer.height * margin
    
    return (inner.center_x >= outer.x1 - margin_x and
            inner.center_x <= outer.x2 + margin_x and
            inner.center_y >= outer.y1 - margin_y and
            inner.center_y <= outer.y2 + margin_y)


# ============================================================================
# ONLINE DETECTOR SERVICE
# ============================================================================

class OnlineShelfDetector:
    """
    Online service for detecting shelf products frame by frame.
    Automatically saves JSON when good frames are detected.
    """
    
    def __init__(self, config: dict = None, model_path: str = None):
        """Initialize the detector with configuration"""
        self.config = config or CONFIG.copy()
        
        if model_path:
            self.config["model_path"] = model_path
        
        self.model = None
        self._load_model()
        
        # Create output directory
        self.output_dir = Path(self.config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistics
        self.frames_processed = 0
        self.good_frames_count = 0
        self.good_frame_indices = []
        
        print(f"✅ OnlineShelfDetector initialized")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Min frame score: {self.config['min_frame_score']}")
        print(f"   Shelf IOU threshold: {self.config['shelf_iou_threshold']}")
    
    def _load_model(self):
        """Load YOLO model"""
        from ultralytics import YOLO
        
        model_path = self.config["model_path"]
        print(f"📦 Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        print(f"✅ Model loaded successfully")
    
    def _run_detection(self, frame: np.ndarray) -> List[BBox]:
        """Run YOLO detection on a frame"""
        results = self.model.predict(frame, conf=0.2, verbose=False)
        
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
    
    def _organize_hierarchical_detections(
        self,
        detections: List[BBox],
        frame_shape: Tuple[int, int, int]
    ) -> List[Dict]:
        """
        Organize detections into hierarchical structure:
        Refrigerator -> Shelves -> Products
        """
        config = self.config
        
        # Separate by class
        fridges = [d for d in detections 
                   if d.class_id == config["refrigerator_class_id"]
                   and d.confidence >= config["refrigerator_conf_threshold"]]
        
        all_shelves = [d for d in detections 
                       if d.class_id == config["shelf_class_id"]
                       and d.confidence >= config["shelf_conf_threshold"]]
        
        all_products = [d for d in detections 
                        if d.class_id == config["product_class_id"]
                        and d.confidence >= config["product_conf_threshold"]]
        
        # Filter overlapping shelves
        filtered_shelves = filter_overlapping_shelves(
            all_shelves, config["shelf_iou_threshold"]
        )
        
        refrigerator_detections = []
        
        for fridge in fridges:
            # Find shelves inside this refrigerator
            fridge_shelves = [s for s in filtered_shelves if is_inside_bbox(s, fridge)]
            
            # Sort shelves
            if config.get("sort_shelves_by_x", True):
                fridge_shelves.sort(key=lambda s: s.center_x)
            else:
                fridge_shelves.sort(key=lambda s: s.center_y)
            
            shelf_detections = []
            total_products = 0
            
            for shelf_idx, shelf in enumerate(fridge_shelves):
                # Determine shelf ID
                if config.get("reverse_shelf_numbering", False):
                    shelf_id = len(fridge_shelves) - 1 - shelf_idx
                else:
                    shelf_id = shelf_idx
                
                # Find products in this shelf
                shelf_products = [p for p in all_products if is_product_in_shelf(p, shelf, config)]
                
                # Sort products within shelf
                if config.get("sort_shelves_by_x", True):
                    if config.get("sort_products_top_to_bottom", True):
                        shelf_products.sort(key=lambda p: p.center_y)
                    else:
                        shelf_products.sort(key=lambda p: -p.center_y)
                else:
                    shelf_products.sort(key=lambda p: p.center_x)
                
                # Create product detections with local coordinates
                product_detections = []
                for prod_idx, product in enumerate(shelf_products):
                    slot_id = prod_idx + 1 if config.get("one_indexed_slots", True) else prod_idx
                    local_coords = calculate_local_coordinates(product, shelf)
                    
                    product_detections.append({
                        "slot_id": slot_id,
                        "global_bbox": product.to_dict(),
                        "local_coordinates": local_coords,
                    })
                
                shelf_detections.append({
                    "shelf_id": shelf_id,
                    "bbox": shelf.to_dict(),
                    "product_count": len(product_detections),
                    "products": product_detections,
                })
                total_products += len(product_detections)
            
            refrigerator_detections.append({
                "bbox": fridge.to_dict(),
                "shelf_count": len(shelf_detections),
                "total_products": total_products,
                "shelves": shelf_detections,
            })
        
        return refrigerator_detections
    
    def _save_json(self, result: Dict, frame_idx: int):
        """Save detection result to JSON file"""
        json_path = self.output_dir / f"frame_{frame_idx:06d}.json"
        
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"   💾 Saved: {json_path}")
    
    def _save_debug_image(self, frame: np.ndarray, detections: List[BBox], frame_idx: int):
        """Save debug visualization image"""
        debug_frame = frame.copy()
        
        colors = {
            0: (0, 255, 0),    # refrigerator - green
            1: (255, 165, 0),  # shelf - orange
            2: (0, 0, 255),    # product - red
        }
        class_names = ["refrigerator", "shelf", "product"]
        
        for det in detections:
            color = colors.get(det.class_id, (128, 128, 128))
            cv2.rectangle(debug_frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
            label = f"{class_names[det.class_id]} {det.confidence:.2f}"
            cv2.putText(debug_frame, label, (det.x1, det.y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        img_path = self.output_dir / f"frame_{frame_idx:06d}_debug.jpg"
        cv2.imwrite(str(img_path), debug_frame)
    
    def process_frame(self, frame: np.ndarray, frame_idx: int) -> Optional[Dict]:
        """
        Process a single frame. If good frame, save JSON immediately.
        
        Args:
            frame: BGR image (numpy array)
            frame_idx: Frame index/number
            
        Returns:
            Detection result dict if good frame, None otherwise
        """
        self.frames_processed += 1
        
        # Run detection
        detections = self._run_detection(frame)
        
        # Separate detections for scoring
        fridges = [d for d in detections 
                   if d.class_id == self.config["refrigerator_class_id"]
                   and d.confidence >= self.config["refrigerator_conf_threshold"]]
        
        shelves = [d for d in detections 
                   if d.class_id == self.config["shelf_class_id"]
                   and d.confidence >= self.config["shelf_conf_threshold"]]
        
        products = [d for d in detections 
                    if d.class_id == self.config["product_class_id"]
                    and d.confidence >= self.config["product_conf_threshold"]]
        
        # Filter shelves
        filtered_shelves = filter_overlapping_shelves(
            shelves, self.config["shelf_iou_threshold"]
        )
        
        # Calculate frame score
        frame_score = calculate_frame_score(
            fridges, filtered_shelves, products, self.config
        )
        
        # Check if this is a good frame
        is_good = (
            frame_score >= self.config["min_frame_score"] and
            len(fridges) > 0 and
            len(filtered_shelves) >= self.config["min_shelves_required"]
        )
        
        if not is_good:
            return None
        
        # Good frame found - organize and save immediately
        self.good_frames_count += 1
        self.good_frame_indices.append(frame_idx)
        
        # Organize hierarchical detections
        refrigerators = self._organize_hierarchical_detections(detections, frame.shape)
        
        # Create result
        result = {
            "frame_idx": frame_idx,
            "timestamp": datetime.now().isoformat(),
            "frame_score": round(frame_score, 4),
            "is_good_frame": True,
            "frame_size": {
                "width": frame.shape[1],
                "height": frame.shape[0],
            },
            "refrigerators": refrigerators,
        }
        
        # Save JSON immediately
        self._save_json(result, frame_idx)
        
        # Optionally save debug image
        if self.config.get("save_debug_images", False):
            self._save_debug_image(frame, detections, frame_idx)
        
        print(f"   ✅ Good frame {frame_idx}: score={frame_score:.2f}, "
              f"shelves={len(filtered_shelves)}, products={len(products)}")
        
        return result
    
    def process_video(self, video_path: str) -> Dict:
        """
        Process entire video online, saving JSON for each good frame immediately.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Summary dict with processing statistics
        """
        print(f"\n🎬 Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        print(f"   Total frames: {total_frames}, FPS: {fps}")
        print(f"   Looking for good frames...\n")
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame - will save JSON immediately if good
            self.process_frame(frame, frame_idx)
            
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"   Progress: {frame_idx}/{total_frames} "
                      f"(found {self.good_frames_count} good frames)")
        
        cap.release()
        
        # Save summary
        summary = {
            "video_path": video_path,
            "total_frames": total_frames,
            "frames_processed": self.frames_processed,
            "good_frames_count": self.good_frames_count,
            "good_frame_indices": self.good_frame_indices,
            "config": {
                "min_frame_score": self.config["min_frame_score"],
                "shelf_iou_threshold": self.config["shelf_iou_threshold"],
                "min_shelves_required": self.config["min_shelves_required"],
            }
        }
        
        summary_path = self.output_dir / "summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📊 Processing complete:")
        print(f"   Total frames: {total_frames}")
        print(f"   Good frames found: {self.good_frames_count}")
        print(f"   Good frame indices: {self.good_frame_indices}")
        print(f"   Summary saved: {summary_path}")
        
        return summary


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # ========== CONFIGURATION ==========
    VIDEO_PATH = "/home/ngoltyakov/36re/data/camera_door2_2025-12-29_09-18-26.mp4"
    MODEL_PATH = "fridge_detection/yolov11s_augmented/weights/best.pt"
    OUTPUT_DIR = "detection_outputs"
    
    # Custom config
    config = CONFIG.copy()
    config["model_path"] = MODEL_PATH
    config["output_dir"] = OUTPUT_DIR
    config["shelf_iou_threshold"] = 0.9
    config["min_frame_score"] = 1.0
    config["min_shelves_required"] = 2
    config["save_debug_images"] = True  # Set to True to save debug images
    
    # Create detector and process video
    detector = OnlineShelfDetector(config=config)
    summary = detector.process_video(VIDEO_PATH)