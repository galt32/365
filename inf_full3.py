"""
Shelf Products Table Visualizer - FIXED
========================================
Processes video with YOLO model inference and visualizes all products in a table.

FIXES:
- Table only appears AFTER the reference frame
- Row ordering: left-to-right in original = row 0 to row N
- Corrected shelf sorting by center_x (for vertical column arrangement)

Features:
- Finds best reference frame with good refrigerator detection
- Runs inference on ORIGINAL frame, then rotates for visualization
- Rotates video frame -90 degrees (counterclockwise) for better vertical display
- Transforms bounding boxes to match rotated frame
- Creates side-by-side visualization: rotated video on left, products table on right
- Products table shows shelves as rows with product crops in cells
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict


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
    
    # Visualization settings
    "table_panel_width": 2500,
    "product_crop_size": (150, 150),
    "cell_padding": 20,
    "row_height": 200,
    "header_height": 80,
    
    # Search settings
    "max_frames_to_search": 100,
    "min_shelves_required": 3,
    
    # Output settings
    "output_fps": 30,
    
    # Coordinate system settings
    "num_shelves": 5,
    # NEW: Sort shelves by X (left-to-right) instead of Y (top-to-bottom)
    "sort_shelves_by_x": True,  # True = shelves are vertical columns, sorted left-to-right
    "reverse_shelf_numbering": False,  # False = left=0, right=N; True = left=N, right=0
    "one_indexed_slots": True,
    "sort_products_top_to_bottom": True,  # Within each shelf column
    
    # Rotation settings
    "rotation_angle": -90,  # Counterclockwise rotation
    
    # Colors for each shelf row
    "shelf_colors": [
        (255, 100, 100),  # Row 0 - Light blue
        (100, 255, 100),  # Row 1 - Light green
        (100, 100, 255),  # Row 2 - Light red
        (255, 255, 100),  # Row 3 - Cyan
        (255, 100, 255),  # Row 4 - Magenta
    ],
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
    
    def rotate_90_ccw(self, original_width: int) -> 'BBox':
        """
        Rotate bbox 90 degrees counterclockwise (-90 degrees).
        After rotation: new_frame is (original_height, original_width)
        Transform: (x, y) -> (y, original_width - x)
        """
        new_x1 = self.y1
        new_y1 = original_width - self.x2
        new_x2 = self.y2
        new_y2 = original_width - self.x1
        
        return BBox(
            x1=int(new_x1),
            y1=int(new_y1),
            x2=int(new_x2),
            y2=int(new_y2),
            class_id=self.class_id,
            confidence=self.confidence
        )


@dataclass
class ProductInfo:
    """Product with its location info"""
    bbox: BBox
    rotated_bbox: BBox
    crop: np.ndarray
    row_id: int
    slot_id: int


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def rotate_frame_ccw(frame: np.ndarray) -> np.ndarray:
    """Rotate frame 90 degrees counterclockwise (-90 degrees)"""
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


def run_detection(model, frame: np.ndarray, conf_threshold: float = 0.25) -> List[BBox]:
    """Run YOLO detection on a frame"""
    results = model.predict(frame, conf=conf_threshold, verbose=False)
    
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


def find_best_reference_frame(
    video_path: str,
    model,
    config: dict,
    max_frame: int = None
) -> Tuple[int, np.ndarray, List[BBox]]:
    """Find the best frame for reference (runs inference on original frame)"""
    print("\n🔍 Searching for best reference frame...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    best_frame_idx = -1
    best_frame = None
    best_detections = []
    best_score = -1
    
    frame_idx = 0
    max_frames = max_frame if max_frame is not None else config["max_frames_to_search"]
    
    print(f"   Searching frames 0-{max_frames}...")
    
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection on ORIGINAL (non-rotated) frame
        detections = run_detection(model, frame, conf_threshold=0.2)
        
        fridges = [d for d in detections 
                   if d.class_id == config["refrigerator_class_id"] 
                   and d.confidence >= config["refrigerator_conf_threshold"]]
        
        shelves = [d for d in detections 
                   if d.class_id == config["shelf_class_id"]
                   and d.confidence >= config["shelf_conf_threshold"]]
        
        products = [d for d in detections 
                    if d.class_id == config["product_class_id"]
                    and d.confidence >= config["product_conf_threshold"]]
        
        if len(fridges) > 0 and len(shelves) >= config["min_shelves_required"]:
            fridge_conf = max(f.confidence for f in fridges)
            score = fridge_conf + len(shelves) * 0.1 + len(products) * 0.05
            
            if score > best_score:
                best_score = score
                best_frame_idx = frame_idx
                best_frame = frame.copy()
                best_detections = detections
                
                print(f"   Frame {frame_idx}: fridge={fridge_conf:.2f}, "
                      f"shelves={len(shelves)}, products={len(products)}, score={score:.2f}")
        
        frame_idx += 1
    
    cap.release()
    
    if best_frame_idx < 0:
        raise ValueError("Could not find a suitable reference frame!")
    
    print(f"\n✅ Best reference frame: {best_frame_idx} (score: {best_score:.2f})")
    return best_frame_idx, best_frame, best_detections


def organize_shelf_products(
    detections: List[BBox],
    original_frame: np.ndarray,
    config: dict
) -> Tuple[Dict[int, List[ProductInfo]], List[BBox], List[BBox]]:
    """
    Organize products by shelf with coordinate transformations.
    
    FIXED: Now sorts shelves by center_x (left-to-right) when sort_shelves_by_x=True
    
    Returns:
        - Dict mapping row_id to list of ProductInfo
        - List of original shelf bboxes
        - List of rotated shelf bboxes
    """
    original_width = original_frame.shape[1]
    original_height = original_frame.shape[0]
    
    # Get shelves
    shelves = [d for d in detections if d.class_id == config["shelf_class_id"]]
    
    # FIXED: Sort by X (left to right) or Y (top to bottom) based on config
    if config.get("sort_shelves_by_x", True):
        # Shelves are vertical columns - sort by X coordinate (left to right)
        shelves.sort(key=lambda s: s.center_x)
        print(f"\n📐 Sorting shelves by X (left-to-right)")
    else:
        # Shelves are horizontal rows - sort by Y coordinate (top to bottom)
        shelves.sort(key=lambda s: s.center_y)
        print(f"\n📐 Sorting shelves by Y (top-to-bottom)")
    
    num_shelves = len(shelves)
    
    # Debug: Print shelf positions
    print(f"   Found {num_shelves} shelves:")
    for idx, shelf in enumerate(shelves):
        print(f"      Shelf {idx}: center_x={shelf.center_x:.0f}, center_y={shelf.center_y:.0f}")
    
    # Create rotated shelf bboxes
    rotated_shelves = [s.rotate_90_ccw(original_width) for s in shelves]
    
    # Get products
    products = [d for d in detections if d.class_id == config["product_class_id"]]
    
    # Assign products to shelves
    shelf_products_internal = defaultdict(list)
    
    for product in products:
        best_shelf_idx = -1
        best_overlap = 0
        
        for shelf_idx, shelf in enumerate(shelves):
            if config.get("sort_shelves_by_x", True):
                # For vertical columns: check X overlap
                overlap_left = max(product.x1, shelf.x1)
                overlap_right = min(product.x2, shelf.x2)
                overlap = max(0, overlap_right - overlap_left)
                
                # Also check Y is within shelf range
                margin = shelf.height * 0.1
                y_in_range = (product.center_y >= (shelf.y1 - margin) and 
                              product.center_y <= (shelf.y2 + margin))
            else:
                # For horizontal rows: check Y overlap
                overlap_top = max(product.y1, shelf.y1)
                overlap_bottom = min(product.y2, shelf.y2)
                overlap = max(0, overlap_bottom - overlap_top)
                
                margin = shelf.width * 0.1
                y_in_range = (product.center_x >= (shelf.x1 - margin) and 
                              product.center_x <= (shelf.x2 + margin))
            
            if y_in_range and overlap > best_overlap:
                best_overlap = overlap
                best_shelf_idx = shelf_idx
        
        # Fallback: find closest shelf if no overlap
        if best_shelf_idx < 0:
            min_dist = float('inf')
            for shelf_idx, shelf in enumerate(shelves):
                if config.get("sort_shelves_by_x", True):
                    dist = abs(product.center_x - shelf.center_x)
                else:
                    dist = abs(product.center_y - shelf.center_y)
                if dist < min_dist:
                    min_dist = dist
                    best_shelf_idx = shelf_idx
        
        if best_shelf_idx >= 0:
            shelf_products_internal[best_shelf_idx].append(product)
    
    # Sort products within each shelf
    for shelf_idx in shelf_products_internal:
        if config.get("sort_shelves_by_x", True):
            # For vertical columns: sort products top-to-bottom (by Y)
            if config.get("sort_products_top_to_bottom", True):
                shelf_products_internal[shelf_idx].sort(key=lambda p: p.center_y)
            else:
                shelf_products_internal[shelf_idx].sort(key=lambda p: -p.center_y)
        else:
            # For horizontal rows: sort products left-to-right (by X)
            shelf_products_internal[shelf_idx].sort(key=lambda p: p.center_x)
    
    # Convert to external row_id and create ProductInfo objects
    shelf_products = {}
    
    for internal_idx, products_list in shelf_products_internal.items():
        # FIXED: Apply reverse numbering if configured
        if config.get("reverse_shelf_numbering", False):
            external_row_id = (num_shelves - 1) - internal_idx
        else:
            # Left shelf = row 0, right shelf = row N
            external_row_id = internal_idx
        
        product_infos = []
        for prod_idx, prod in enumerate(products_list):
            if config.get("one_indexed_slots", True):
                slot_id = prod_idx + 1
            else:
                slot_id = prod_idx
            
            # Crop from original frame
            pad = 3
            x1 = max(0, prod.x1 - pad)
            y1 = max(0, prod.y1 - pad)
            x2 = min(original_frame.shape[1], prod.x2 + pad)
            y2 = min(original_frame.shape[0], prod.y2 + pad)
            
            crop = original_frame[y1:y2, x1:x2]
            if crop.size > 0:
                # Rotate the crop as well for consistent display
                crop = rotate_frame_ccw(crop)
                crop = cv2.resize(crop, config["product_crop_size"])
            else:
                crop = np.ones((config["product_crop_size"][1], 
                               config["product_crop_size"][0], 3), dtype=np.uint8) * 200
            
            rotated_bbox = prod.rotate_90_ccw(original_width)
            
            product_infos.append(ProductInfo(
                bbox=prod,
                rotated_bbox=rotated_bbox,
                crop=crop,
                row_id=external_row_id,
                slot_id=slot_id
            ))
        
        shelf_products[external_row_id] = product_infos
    
    print(f"\n📊 Shelf organization (detected {num_shelves} shelves):")
    for row_id in sorted(shelf_products.keys()):
        products_in_shelf = shelf_products[row_id]
        print(f"   Row {row_id}: {len(products_in_shelf)} products")
    
    return shelf_products, shelves, rotated_shelves


def draw_detections_rotated(
    rotated_frame: np.ndarray,
    rotated_detections: List[BBox],
    class_names: List[str],
    config: dict
) -> np.ndarray:
    """Draw detection boxes on rotated frame"""
    
    colors = {
        0: (0, 255, 0),    # refrigerator - green
        1: (255, 165, 0),  # shelf - orange
        2: (0, 0, 255),    # product - red
    }
    
    frame = rotated_frame.copy()
    
    for det in rotated_detections:
        color = colors.get(det.class_id, (128, 128, 128))
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        
        if det.class_id < len(class_names):
            label = f"{class_names[det.class_id]} {det.confidence:.2f}"
        else:
            label = f"Class{det.class_id} {det.confidence:.2f}"
        
        cv2.putText(frame, label, (det.x1, det.y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    
    return frame


def create_products_table(
    shelf_products: Dict[int, List[ProductInfo]],
    panel_width: int,
    panel_height: int,
    config: dict
) -> np.ndarray:
    """Create the products table panel showing all shelves and products"""
    
    panel = np.ones((panel_height, panel_width, 3), dtype=np.uint8) * 240
    
    # Draw header
    cv2.rectangle(panel, (0, 0), (panel_width, config["header_height"]), (60, 60, 60), -1)
    cv2.putText(panel, "PRODUCTS TABLE", (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    
    # Get all row IDs
    all_row_ids = sorted(shelf_products.keys())
    
    if not all_row_ids:
        cv2.putText(panel, "No products detected", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)
        return panel
    
    # Calculate row dimensions
    available_height = panel_height - config["header_height"] - 30
    num_rows = max(all_row_ids) + 1 if all_row_ids else 5
    row_height = min(config["row_height"], available_height // num_rows)
    
    crop_size = config["product_crop_size"]
    cell_padding = config["cell_padding"]
    
    # Draw each shelf row (row 0 at top, row N at bottom)
    y_start = config["header_height"] + 10
    
    for display_idx, row_id in enumerate(sorted(all_row_ids)):
        y = y_start + display_idx * row_height
        
        if y + row_height > panel_height - 20:
            break
        
        # Get color for this row
        color_idx = row_id % len(config["shelf_colors"])
        row_color = config["shelf_colors"][color_idx]
        
        # Draw row background
        cv2.rectangle(panel, (10, y), (panel_width - 10, y + row_height - 10), 
                      row_color, -1)
        cv2.rectangle(panel, (10, y), (panel_width - 10, y + row_height - 10), 
                      (100, 100, 100), 2)
        
        # Draw row label
        cv2.putText(panel, f"Row {row_id}", (15, y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        
        # Draw products in this row
        products = shelf_products.get(row_id, [])
        x_offset = 150  # Start after row label
        
        for prod in products:
            if x_offset + crop_size[0] + cell_padding > panel_width - 10:
                break  # Don't overflow
            
            # Draw product crop
            crop_y = y + (row_height - crop_size[1]) // 2 - 2
            
            # Border around crop
            cv2.rectangle(panel, 
                         (x_offset - 3, crop_y - 3),
                         (x_offset + crop_size[0] + 3, crop_y + crop_size[1] + 3),
                         (50, 50, 50), 3)
            
            # Place crop
            if prod.crop is not None and prod.crop.size > 0:
                panel[crop_y:crop_y + crop_size[1], 
                      x_offset:x_offset + crop_size[0]] = prod.crop
            
            # Draw slot number
            slot_label = f"S{prod.slot_id}"
            cv2.putText(panel, slot_label, (x_offset + 10, crop_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
            x_offset += crop_size[0] + cell_padding + 10
        
        # Show product count
        count_text = f"({len(products)})"
        cv2.putText(panel, count_text, (panel_width - 100, y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 50), 2)
    
    # Draw total count at bottom
    total_products = sum(len(p) for p in shelf_products.values())
    cv2.putText(panel, f"Total: {total_products} products", 
                (20, panel_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)
    
    return panel


def create_waiting_panel(
    panel_width: int,
    panel_height: int,
    frame_idx: int,
    ref_frame_idx: int,
    config: dict
) -> np.ndarray:
    """Create a blank white panel before reference frame is reached"""
    
    # Just a blank white panel
    panel = np.ones((panel_height, panel_width, 3), dtype=np.uint8) * 255
    
    return panel


def add_shelf_labels_to_frame(
    frame: np.ndarray,
    shelf_products: Dict[int, List[ProductInfo]],
    config: dict
) -> np.ndarray:
    """Add shelf row labels and product slot labels to the rotated frame"""
    
    frame = frame.copy()
    
    for row_id, products in shelf_products.items():
        if not products:
            continue
        
        color_idx = row_id % len(config["shelf_colors"])
        color = config["shelf_colors"][color_idx]
        
        for prod in products:
            bbox = prod.rotated_bbox
            
            # Draw colored border around product
            cv2.rectangle(frame, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), color, 2)
            
            # Draw label background
            label = f"R{row_id}:S{prod.slot_id}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            
            cv2.rectangle(frame,
                         (bbox.x1, bbox.y1 - text_h - 6),
                         (bbox.x1 + text_w + 6, bbox.y1),
                         color, -1)
            
            cv2.putText(frame, label, (bbox.x1 + 3, bbox.y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return frame


# ============================================================================
# MAIN PROCESSING FUNCTION  
# ============================================================================

def process_video(
    video_path: str,
    output_path: str,
    config: dict = CONFIG
):
    """Main function to process video and create visualization."""
    from ultralytics import YOLO
    
    print("\n" + "="*60)
    print("🎬 SHELF PRODUCTS TABLE VISUALIZER (FIXED)")
    print("="*60)
    print(f"Video: {video_path}")
    print(f"Output: {output_path}")
    
    print("\n📐 Coordinate System:")
    print(f"   Rotation: {config['rotation_angle']} degrees (counterclockwise)")
    print(f"   Shelf sorting: {'by X (left-to-right)' if config.get('sort_shelves_by_x', True) else 'by Y (top-to-bottom)'}")
    print(f"   Shelf numbering: {'reversed (right=0)' if config.get('reverse_shelf_numbering', False) else 'normal (left=0)'}")
    print(f"   Slot indexing: {'1-indexed' if config.get('one_indexed_slots', True) else '0-indexed'}")
    
    # Load model
    print("\n📦 Loading YOLO model...")
    model = YOLO(config["model_path"])
    
    # Find best reference frame
    ref_frame_idx, ref_frame, ref_detections = find_best_reference_frame(
        video_path, model, config
    )
    
    original_width = ref_frame.shape[1]
    original_height = ref_frame.shape[0]
    
    # Organize shelves and products (using original detections)
    shelf_products, original_shelves, rotated_shelves = organize_shelf_products(
        ref_detections, ref_frame, config
    )
    
    # Create rotated reference frame for debugging
    rotated_ref = rotate_frame_ccw(ref_frame)
    rotated_detections = [d.rotate_90_ccw(original_width) for d in ref_detections]
    
    # Save debug reference frame
    debug_frame = draw_detections_rotated(
        rotated_ref, rotated_detections,
        ["refrigerator", "shelf", "product"], config
    )
    debug_frame = add_shelf_labels_to_frame(debug_frame, shelf_products, config)
    cv2.imwrite("reference_frame_rotated_debug.jpg", debug_frame)
    print(f"\n💾 Saved rotated reference frame to: reference_frame_rotated_debug.jpg")
    
    # Open video for processing
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Original video: {frame_width}x{frame_height} @ {fps}fps, {total_frames} frames")
    
    # After rotation: width and height swap
    rotated_width = frame_height
    rotated_height = frame_width
    
    print(f"📹 Rotated video: {rotated_width}x{rotated_height}")
    print(f"\n⏳ Table will appear after frame {ref_frame_idx}")
    
    output_width = rotated_width + config["table_panel_width"]
    output_height = rotated_height
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, config["output_fps"], 
                          (output_width, output_height))
    
    # Process video
    print("\n🎥 Processing video...")
    
    frame_idx = 0
    table_visible = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection on ORIGINAL frame (before rotation)
        current_detections = run_detection(model, frame, conf_threshold=0.3)
        
        # Rotate frame for visualization
        rotated_frame = rotate_frame_ccw(frame)
        
        # Rotate detections to match rotated frame
        rotated_dets = [d.rotate_90_ccw(frame_width) for d in current_detections]
        
        # Draw detections on rotated frame
        frame_with_boxes = draw_detections_rotated(
            rotated_frame, rotated_dets,
            ["refrigerator", "shelf", "product"], config
        )
        
        # Add frame counter
        cv2.putText(frame_with_boxes, f"Frame: {frame_idx}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Check if we've reached reference frame
        if frame_idx >= ref_frame_idx:
            if not table_visible:
                table_visible = True
                print(f"\n📊 Table now visible (frame {frame_idx})")
            
            cv2.putText(frame_with_boxes, "REFERENCE FRAME" if frame_idx == ref_frame_idx else "", 
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Create products table panel
            table_panel = create_products_table(
                shelf_products,
                config["table_panel_width"],
                rotated_height,
                config
            )
        else:
            # Show blank white panel before reference frame
            table_panel = create_waiting_panel(
                config["table_panel_width"],
                rotated_height,
                frame_idx,
                ref_frame_idx,
                config
            )
        
        # Combine frame and table
        combined = np.hstack([frame_with_boxes, table_panel])
        out.write(combined)
        
        if frame_idx % 100 == 0:
            print(f"   Processed {frame_idx}/{total_frames} frames...")
        
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"\n✅ Processing complete!")
    print(f"   Total frames: {frame_idx}")
    print(f"   Output saved to: {output_path}")
    
    # Summary
    print("\n📊 Products Summary:")
    total = 0
    for row_id in sorted(shelf_products.keys()):
        count = len(shelf_products[row_id])
        total += count
        print(f"   Row {row_id}: {count} products")
    print(f"   Total: {total} products")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # ========== MODIFY THESE PATHS ==========
    #VIDEO_PATH = "/home/ngoltyakov/36re/data/camera_door2_2025-11-27_15-10-36.mp4"
    #VIDEO_PATH = "/home/ngoltyakov/36re/data/camera_door2_2025-12-29_09-20-54.mp4"
    VIDEO_PATH = "/home/ngoltyakov/36re/data/camera_door2_2025-12-29_09-18-26.mp4"
    OUTPUT_PATH = "shelf_products_table_output4.mp4"
    
    # Model path
    CONFIG["model_path"] = "fridge_detection/yolov11s_augmented/weights/best.pt"
    
    # ========== COORDINATE SYSTEM SETTINGS ==========
    # FIXED: Sort shelves by X (left-to-right columns)
    CONFIG["sort_shelves_by_x"] = True  # True = shelves are vertical columns
    
    # FIXED: left shelf = row 0, right shelf = row N
    CONFIG["reverse_shelf_numbering"] = False  # False = left=0, right=N
    
    # Slots within each shelf
    CONFIG["one_indexed_slots"] = True        # slots start from 1
    CONFIG["sort_products_top_to_bottom"] = True  # within each column
    
    # Table visualization settings
    CONFIG["table_panel_width"] = 2500
    CONFIG["product_crop_size"] = (150, 150)
    CONFIG["row_height"] = 200
    
    process_video(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        config=CONFIG
    )