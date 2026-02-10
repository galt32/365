"""
SuperGlue Image Matching Script
Given coordinates in one image, find corresponding coordinates in another image
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# You need to clone the SuperGlue repo and add it to path
# git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git
sys.path.append('SuperGluePretrainedNetwork')

from models.matching import Matching
from models.utils import frame2tensor


class SuperGlueImageMatcher:
    def __init__(self, weights='outdoor', max_keypoints=1024, keypoint_threshold=0.005,
                 match_threshold=0.2, sinkhorn_iterations=20, nms_radius=4):
        """
        Initialize SuperGlue matcher
        
        Args:
            weights: 'indoor' or 'outdoor' pretrained weights
            max_keypoints: Maximum number of keypoints detected by Superpoint
            keypoint_threshold: SuperPoint keypoint detector confidence threshold
            match_threshold: SuperGlue match threshold
            sinkhorn_iterations: Number of Sinkhorn iterations
            nms_radius: SuperPoint Non Maximum Suppression radius
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'Running inference on device "{self.device}"')
        
        config = {
            'superpoint': {
                'nms_radius': nms_radius,
                'keypoint_threshold': keypoint_threshold,
                'max_keypoints': max_keypoints
            },
            'superglue': {
                'weights': weights,
                'sinkhorn_iterations': sinkhorn_iterations,
                'match_threshold': match_threshold,
            }
        }
        
        self.matching = Matching(config).eval().to(self.device)
        self.keys = ['keypoints', 'scores', 'descriptors']
        
    def load_image(self, image_path, resize=None):
        """
        Load and preprocess image
        
        Args:
            image_path: Path to image file
            resize: Tuple (width, height) to resize image, or None to keep original size
            
        Returns:
            image: Original image (grayscale)
            tensor: Preprocessed tensor for model
            scale: Scale factors (scale_x, scale_y) if resized
        """
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Cannot load image from {image_path}')
        
        original_size = image.shape[:2]  # (height, width)
        scale = [1.0, 1.0]
        
        if resize is not None:
            image = cv2.resize(image, resize)
            # Calculate scale factors (new/original)
            scale = [resize[0] / original_size[1], resize[1] / original_size[0]]  # [scale_x, scale_y]
        
        tensor = frame2tensor(image, self.device)
        return image, tensor, scale
    
    def match_images(self, image0_path, image1_path, resize=None):
        """
        Match two images using SuperGlue
        
        Args:
            image0_path: Path to first image
            image1_path: Path to second image
            resize: Optional resize dimensions (width, height)
            
        Returns:
            Dictionary containing matching results
        """
        # Load images
        image0, tensor0, scale0 = self.load_image(image0_path, resize)
        image1, tensor1, scale1 = self.load_image(image1_path, resize)
        
        # Perform matching
        with torch.no_grad():
            pred = self.matching({'image0': tensor0, 'image1': tensor1})
        
        # Extract predictions
        pred = {k: v[0].cpu().numpy() for k, v in pred.items()}
        kpts0, kpts1 = pred['keypoints0'], pred['keypoints1']
        matches, conf = pred['matches0'], pred['matching_scores0']
        
        # Keep valid matches
        valid = matches > -1
        mkpts0 = kpts0[valid]
        mkpts1 = kpts1[matches[valid]]
        mconf = conf[valid]
        
        return {
            'image0': image0,
            'image1': image1,
            'keypoints0': kpts0,
            'keypoints1': kpts1,
            'matches': matches,
            'matched_keypoints0': mkpts0,
            'matched_keypoints1': mkpts1,
            'match_confidence': mconf,
            'scale0': scale0,
            'scale1': scale1
        }
    
    def find_corresponding_point(self, x, y, match_results, search_radius=10):
        """
        Given coordinates (x, y) in image0, find corresponding coordinates in image1
        
        Args:
            x, y: Coordinates in image0
            match_results: Results from match_images()
            search_radius: Pixel radius to search for nearest keypoint
            
        Returns:
            Dictionary with corresponding point info or None if no match found
        """
        mkpts0 = match_results['matched_keypoints0']
        mkpts1 = match_results['matched_keypoints1']
        mconf = match_results['match_confidence']
        
        # Find nearest matched keypoint to the query point
        query_point = np.array([x, y])
        distances = np.linalg.norm(mkpts0 - query_point, axis=1)
        
        # Find the closest match within search radius
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        
        if min_distance > search_radius:
            return None
        
        # Get corresponding point in image1
        corresponding_point = mkpts1[min_idx]
        confidence = mconf[min_idx]
        
        return {
            'query_point': (x, y),
            'nearest_match_in_image0': tuple(mkpts0[min_idx]),
            'corresponding_point_in_image1': tuple(corresponding_point),
            'distance_to_nearest_match': min_distance,
            'match_confidence': confidence
        }
    
    def find_corresponding_point_homography(self, x, y, match_results, min_matches=4):
        """
        Use homography to find corresponding point (more accurate for planar scenes)
        
        Args:
            x, y: Coordinates in image0
            match_results: Results from match_images()
            min_matches: Minimum number of matches required for homography
            
        Returns:
            Corresponding coordinates in image1 or None
        """
        mkpts0 = match_results['matched_keypoints0']
        mkpts1 = match_results['matched_keypoints1']
        
        if len(mkpts0) < min_matches:
            print(f"Not enough matches for homography: {len(mkpts0)} < {min_matches}")
            return None
        
        # Compute homography
        H, mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, 5.0)
        
        if H is None:
            print("Failed to compute homography")
            return None
        
        # Transform the point
        point = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, H)
        
        return {
            'query_point': (x, y),
            'corresponding_point_in_image1': tuple(transformed[0, 0]),
            'homography_matrix': H,
            'num_matches': len(mkpts0),
            'inliers': int(mask.sum()) if mask is not None else 0
        }
    
    def visualize_matches(self, match_results, point_result=None, save_path=None):
        """
        Visualize matching results
        
        Args:
            match_results: Results from match_images()
            point_result: Optional result from find_corresponding_point()
            save_path: Optional path to save visualization
        """
        image0 = match_results['image0']
        image1 = match_results['image1']
        mkpts0 = match_results['matched_keypoints0']
        mkpts1 = match_results['matched_keypoints1']
        
        # Create side-by-side visualization
        H0, W0 = image0.shape
        H1, W1 = image1.shape
        H = max(H0, H1)
        W = W0 + W1
        
        out = 255 * np.ones((H, W, 3), dtype=np.uint8)
        out[:H0, :W0, :] = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
        out[:H1, W0:, :] = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        
        # Draw matches
        for i in range(len(mkpts0)):
            pt0 = tuple(mkpts0[i].astype(int))
            pt1 = tuple((mkpts1[i] + np.array([W0, 0])).astype(int))
            
            # Color based on confidence
            color = (0, 255, 0)  # Green for matches
            cv2.line(out, pt0, pt1, color, 1, cv2.LINE_AA)
            cv2.circle(out, pt0, 2, color, -1, cv2.LINE_AA)
            cv2.circle(out, pt1, 2, color, -1, cv2.LINE_AA)
        
        # Highlight the specific point correspondence if provided
        if point_result is not None:
            if 'nearest_match_in_image0' in point_result:
                # For nearest match method
                pt0_query = tuple(np.array(point_result['query_point']).astype(int))
                pt0_match = tuple(np.array(point_result['nearest_match_in_image0']).astype(int))
                pt1_match = tuple((np.array(point_result['corresponding_point_in_image1']) + 
                                 np.array([W0, 0])).astype(int))
                
                # Draw query point in red
                cv2.circle(out, pt0_query, 8, (255, 0, 0), 2, cv2.LINE_AA)
                # Draw matched points and line in blue
                cv2.circle(out, pt0_match, 6, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(out, pt1_match, 6, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.line(out, pt0_match, pt1_match, (0, 0, 255), 2, cv2.LINE_AA)
                
            elif 'homography_matrix' in point_result:
                # For homography method
                pt0 = tuple(np.array(point_result['query_point']).astype(int))
                pt1 = tuple((np.array(point_result['corresponding_point_in_image1']) + 
                           np.array([W0, 0])).astype(int))
                
                cv2.circle(out, pt0, 8, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(out, pt1, 8, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.line(out, pt0, pt1, (255, 0, 0), 3, cv2.LINE_AA)
        
        # Display or save
        if save_path:
            cv2.imwrite(save_path, out)
            print(f"Visualization saved to {save_path}")
        else:
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.title(f'SuperGlue Matches: {len(mkpts0)} correspondences')
            plt.tight_layout()
            plt.show()
        
        return out


def main():
    """Example usage"""
    # Initialize matcher
    matcher = SuperGlueImageMatcher(
        weights='outdoor',  # Use 'indoor' for indoor scenes
        max_keypoints=2048,
        match_threshold=0.2
    )
    
    # Paths to your images
    image1_path ='/Users/ng/Downloads/coords7 2/coords7/coord_data/camera_door2_2025-11-27_16-42-49/door2/frame_000163.jpg' 
    image0_path = '/Users/ng/Downloads/coords7 2/coords7/coord_data/camera_door2_2025-11-27_16-42-49/bottom/frame_000167.jpg'  # First image
      # Second image
    
    # Optional: resize images for faster processing
    # resize = (640, 480)  # (width, height)
    resize = None
    
    # Match images
    print("Matching images...")
    match_results = matcher.match_images(image0_path, image1_path, resize=resize)
    print(f"Found {len(match_results['matched_keypoints0'])} matches")
    
    # Example: Find corresponding point for coordinates (100, 150) in image0
    x, y = 100, 150
    
    # Method 1: Find nearest matched keypoint
    print(f"\nMethod 1: Finding nearest match for point ({x}, {y})...")
    point_result = matcher.find_corresponding_point(x, y, match_results, search_radius=20)
    
    if point_result:
        print(f"Query point: {point_result['query_point']}")
        print(f"Nearest match in image0: {point_result['nearest_match_in_image0']}")
        print(f"Corresponding point in image1: {point_result['corresponding_point_in_image1']}")
        print(f"Distance to nearest match: {point_result['distance_to_nearest_match']:.2f} pixels")
        print(f"Match confidence: {point_result['match_confidence']:.3f}")
    else:
        print("No match found within search radius")
    
    # Method 2: Use homography (better for planar scenes)
    print(f"\nMethod 2: Using homography transformation...")
    homography_result = matcher.find_corresponding_point_homography(x, y, match_results)
    
    if homography_result:
        print(f"Query point: {homography_result['query_point']}")
        print(f"Corresponding point in image1: {homography_result['corresponding_point_in_image1']}")
        print(f"Homography inliers: {homography_result['inliers']}/{homography_result['num_matches']}")
    else:
        print("Failed to compute homography")
    
    # Visualize results
    print("\nGenerating visualization...")
    matcher.visualize_matches(
        match_results, 
        point_result=homography_result if homography_result else point_result,
        save_path='matches_visualization.jpg'
    )


if __name__ == '__main__':
    main()