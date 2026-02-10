#!/usr/bin/env python3
"""
=============================================================================
PRETRAINED FEATURE MATCHER - INFERENCE WITH IMAGE MATCHING
=============================================================================
Enhanced inference for pretrained backbone models that:
1. First finds best matching images using feature similarity
2. Then performs coordinate mapping on matched pairs

Author: Claude
Date: 2025
=============================================================================
"""

import numpy as np
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models
    from torchvision import transforms
except ImportError:
    print("ERROR: PyTorch required. Install: pip install torch torchvision")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("ERROR: matplotlib required. Install: pip install matplotlib")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: PIL required. Install: pip install pillow")
    sys.exit(1)

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("ERROR: scikit-learn required. Install: pip install scikit-learn")
    sys.exit(1)


# ============================================================================
# MODEL ARCHITECTURE (from training script)
# ============================================================================

class PretrainedFeatureExtractor(nn.Module):
    """Feature extractor using pretrained CNN backbones"""
    
    def __init__(
        self,
        backbone: str = 'resnet34',
        pretrained: bool = True,
        feature_dim: int = 128,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        self.backbone_name = backbone
        self.feature_dim = feature_dim
        
        # Load pretrained backbone
        if backbone == 'resnet18':
            base_model = models.resnet18(pretrained=pretrained)
            backbone_dim = 512
        elif backbone == 'resnet34':
            base_model = models.resnet34(pretrained=pretrained)
            backbone_dim = 512
        elif backbone == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            backbone_dim = 2048
        elif backbone == 'resnet101':
            base_model = models.resnet101(pretrained=pretrained)
            backbone_dim = 2048
        elif backbone == 'efficientnet_b0':
            base_model = models.efficientnet_b0(pretrained=pretrained)
            backbone_dim = 1280
        elif backbone == 'efficientnet_b1':
            base_model = models.efficientnet_b1(pretrained=pretrained)
            backbone_dim = 1280
        elif backbone == 'efficientnet_b2':
            base_model = models.efficientnet_b2(pretrained=pretrained)
            backbone_dim = 1408
        elif backbone == 'efficientnet_b3':
            base_model = models.efficientnet_b3(pretrained=pretrained)
            backbone_dim = 1536
        elif backbone == 'mobilenet_v3_small':
            base_model = models.mobilenet_v3_small(pretrained=pretrained)
            backbone_dim = 576
        elif backbone == 'mobilenet_v3_large':
            base_model = models.mobilenet_v3_large(pretrained=pretrained)
            backbone_dim = 960
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Extract feature extractor (remove classification head)
        if 'resnet' in backbone:
            self.backbone = nn.Sequential(
                base_model.conv1,
                base_model.bn1,
                base_model.relu,
                base_model.maxpool,
                base_model.layer1,
                base_model.layer2,
                base_model.layer3,
                base_model.layer4
            )
        elif 'efficientnet' in backbone:
            self.backbone = base_model.features
        elif 'mobilenet' in backbone:
            self.backbone = base_model.features
        else:
            raise ValueError(f"Backbone extraction not implemented for {backbone}")
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Projection layer to desired feature dimension
        self.projection = nn.Sequential(
            nn.Conv2d(backbone_dim, feature_dim, kernel_size=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # ImageNet normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] - input image (already 0-1 normalized)
        Returns:
            [B, D, H', W'] - feature map
        """
        # Apply ImageNet normalization
        x = self.normalize(x)
        
        # Extract features
        x = self.backbone(x)
        
        # Project to desired dimension
        x = self.projection(x)
        
        return x


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        B, N, D = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        
        return out


class CrossAttention(nn.Module):
    """Cross-attention between two feature sets"""
    
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x1, x2):
        B, N1, D = x1.shape
        N2 = x2.shape[1]
        
        q = self.q_proj(x1).reshape(B, N1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x2).reshape(B, N2, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x2).reshape(B, N2, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N1, D)
        out = self.out_proj(out)
        
        return out


class AttentionBlock(nn.Module):
    """Transformer block with self-attention and cross-attention"""
    
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(dim, num_heads)
        self.cross_attn = CrossAttention(dim, num_heads)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
    def forward(self, x, context):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), context)
        x = x + self.ffn(self.norm3(x))
        
        return x


class FeatureCoordMatcher(nn.Module):
    """Feature-based coordinate matcher with pretrained backbone"""
    
    def __init__(
        self,
        backbone: str = 'resnet34',
        pretrained: bool = True,
        freeze_backbone: bool = False,
        feature_dim: int = 128,
        num_attention_layers: int = 4,
        num_heads: int = 4,
        patch_size: int = 32
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.patch_size = patch_size
        self.backbone_name = backbone
        
        # Pretrained feature extractor (shared for both images)
        self.feature_extractor = PretrainedFeatureExtractor(
            backbone=backbone,
            pretrained=pretrained,
            feature_dim=feature_dim,
            freeze_backbone=freeze_backbone
        )
        
        # Attention layers
        self.attention_layers = nn.ModuleList([
            AttentionBlock(feature_dim, num_heads)
            for _ in range(num_attention_layers)
        ])
        
        # Coordinate prediction head
        self.coord_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 2)
        )
        
    def extract_patch_features(self, feature_map, positions, patch_size=7):
        """Extract features around specific positions"""
        B, D, H, W = feature_map.shape
        
        x = (positions[:, 0] * W).long()
        y = (positions[:, 1] * H).long()
        
        x = torch.clamp(x, patch_size//2, W - patch_size//2 - 1)
        y = torch.clamp(y, patch_size//2, H - patch_size//2 - 1)
        
        patches = []
        for b in range(B):
            x_start = x[b] - patch_size // 2
            y_start = y[b] - patch_size // 2
            
            patch = feature_map[b, :, y_start:y_start+patch_size, x_start:x_start+patch_size]
            patch = patch.flatten(1).t()
            patches.append(patch)
        
        return torch.stack(patches, dim=0)
    
    def forward(self, source_img, target_img, source_pos):
        """
        Args:
            source_img: [B, 3, H1, W1] - source view image
            target_img: [B, 3, H2, W2] - target view image
            source_pos: [B, 2] - normalized query position in source image
            
        Returns:
            predicted_pos: [B, 2] - predicted normalized position in target
        """
        # Extract features using pretrained backbone
        source_features = self.feature_extractor(source_img)
        target_features = self.feature_extractor(target_img)
        
        # Extract patch around query point in source
        source_patch = self.extract_patch_features(source_features, source_pos)
        
        # Flatten target features
        B, D, H, W = target_features.shape
        target_flat = target_features.flatten(2).transpose(1, 2)
        
        # Apply attention layers
        query_features = source_patch
        for layer in self.attention_layers:
            query_features = layer(query_features, target_flat)
        
        # Global pooling
        query_global = query_features.mean(dim=1)
        
        # Predict coordinates
        pred_coords = self.coord_head(query_global)
        pred_coords = torch.sigmoid(pred_coords)
        
        return pred_coords
    
    def extract_global_features(self, img):
        """Extract global image descriptor for matching"""
        features = self.feature_extractor(img)  # [B, D, H, W]
        # Global average pooling
        global_feat = F.adaptive_avg_pool2d(features, (1, 1))  # [B, D, 1, 1]
        global_feat = global_feat.view(global_feat.size(0), -1)  # [B, D]
        return global_feat


# ============================================================================
# IMAGE MATCHER
# ============================================================================

class ImageMatcher:
    """Find best matching images using feature similarity"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.eval()
    
    def compute_image_descriptor(self, img_path: str, image_size: int = 256) -> np.ndarray:
        """Compute global descriptor for an image"""
        # Load and preprocess
        img = Image.open(img_path).convert('RGB')
        img = img.resize((image_size, image_size), Image.BILINEAR)
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            descriptor = self.model.extract_global_features(img)
        
        return descriptor.cpu().numpy()[0]
    
    def find_best_matches(
        self,
        source_images: List[str],
        target_images: List[str],
        top_k: int = 5,
        image_size: int = 256
    ) -> List[List[Tuple[str, float]]]:
        """
        Find best matching target images for each source image
        
        Args:
            source_images: List of source image paths
            target_images: List of target image paths
            top_k: Number of top matches to return
            image_size: Image size for feature extraction
            
        Returns:
            List of [(target_path, similarity_score), ...] for each source
        """
        print(f"\n{'=' * 70}")
        print("COMPUTING IMAGE DESCRIPTORS FOR MATCHING")
        print("=" * 70)
        
        # Compute descriptors for source images
        print(f"Computing descriptors for {len(source_images)} source images...")
        source_descriptors = []
        for i, img_path in enumerate(source_images):
            desc = self.compute_image_descriptor(img_path, image_size)
            source_descriptors.append(desc)
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(source_images)} source images")
        source_descriptors = np.array(source_descriptors)
        
        # Compute descriptors for target images
        print(f"\nComputing descriptors for {len(target_images)} target images...")
        target_descriptors = []
        for i, img_path in enumerate(target_images):
            desc = self.compute_image_descriptor(img_path, image_size)
            target_descriptors.append(desc)
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(target_images)} target images")
        target_descriptors = np.array(target_descriptors)
        
        # Compute similarity matrix
        print(f"\nComputing similarity matrix...")
        similarity = cosine_similarity(source_descriptors, target_descriptors)
        
        # Find top-k matches for each source
        matches = []
        for i in range(len(source_images)):
            scores = similarity[i]
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            source_matches = [
                (target_images[idx], float(scores[idx]))
                for idx in top_indices
            ]
            
            matches.append(source_matches)
        
        print(f"✓ Found top-{top_k} matches for each source image")
        
        return matches


# ============================================================================
# ENHANCED INFERENCE ENGINE
# ============================================================================

class EnhancedFeatureMatcherInference:
    """Inference with image matching + coordinate prediction"""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get model config
        config = checkpoint.get('model_config', {})
        backbone = config.get('backbone', 'resnet34')
        feature_dim = config.get('feature_dim', 128)
        
        print(f"Loading model with config:")
        print(f"  Backbone: {backbone}")
        print(f"  Feature dim: {feature_dim}")
        
        # Initialize model
        self.model = FeatureCoordMatcher(
            backbone=backbone,
            pretrained=False,  # We're loading trained weights
            freeze_backbone=False,
            feature_dim=feature_dim,
            num_attention_layers=4,
            num_heads=4
        ).to(device)
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Initialize matcher
        self.matcher = ImageMatcher(self.model, device)
        
        print(f"✓ Model loaded: {model_path}")
        print(f"  Device: {device}")
    
    def load_and_preprocess_image(self, path: str, size: int = 256) -> torch.Tensor:
        """Load and preprocess image"""
        img = Image.open(path).convert('RGB')
        img = img.resize((size, size), Image.BILINEAR)
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        return img.unsqueeze(0)
    
    def predict_coordinate(
        self,
        source_img_path: str,
        target_img_path: str,
        source_pos: np.ndarray
    ) -> np.ndarray:
        """Predict target coordinate"""
        source_img = self.load_and_preprocess_image(source_img_path).to(self.device)
        target_img = self.load_and_preprocess_image(target_img_path).to(self.device)
        
        source_pos_t = torch.from_numpy(source_pos).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            pred_pos = self.model(source_img, target_img, source_pos_t)
        
        return pred_pos.cpu().numpy()[0]


# ============================================================================
# DATA DISCOVERY
# ============================================================================

def discover_all_images(parent_dir: str, view_type: str) -> Tuple[List[str], List[str]]:
    """
    Discover all source and target images
    
    Returns:
        (source_images, target_images) - Lists of image paths
    """
    source_images = []
    target_images = []
    
    if not os.path.exists(parent_dir):
        return source_images, target_images
    
    for folder in os.listdir(parent_dir):
        folder_path = os.path.join(parent_dir, folder)
        
        if not os.path.isdir(folder_path):
            continue
        
        # Check for source view folder
        source_folder = os.path.join(folder_path, view_type)
        if os.path.isdir(source_folder):
            for img_file in os.listdir(source_folder):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    source_images.append(os.path.join(source_folder, img_file))
        
        # Check for target (door2) folder
        target_folder = os.path.join(folder_path, 'door2')
        if os.path.isdir(target_folder):
            for img_file in os.listdir(target_folder):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(target_folder, img_file)
                    if img_path not in target_images:
                        target_images.append(img_path)
    
    return sorted(source_images), sorted(target_images)


def load_ground_truth_data(parent_dir: str, view_type: str) -> Dict:
    """Load ground truth coordinate data for evaluation"""
    coord_file = f'coords_{view_type}.json'
    gt_data = {}
    
    for folder in os.listdir(parent_dir):
        folder_path = os.path.join(parent_dir, folder)
        
        if not os.path.isdir(folder_path):
            continue
        
        coords_file = os.path.join(folder_path, coord_file)
        if not os.path.exists(coords_file):
            continue
        
        with open(coords_file, 'r') as f:
            coords_data = json.load(f)
        
        for entry in coords_data:
            # Parse paths
            door2_parts = entry['file1_path'].split('/')
            view_parts = entry['file2_path'].split('/')
            
            door2_filename = door2_parts[-1]
            view_filename = view_parts[-1]
            
            door2_path = os.path.join(folder_path, 'door2', door2_filename)
            view_path = os.path.join(folder_path, view_type, view_filename)
            
            if not os.path.exists(door2_path) or not os.path.exists(view_path):
                continue
            
            # Store ground truth matching
            if view_path not in gt_data:
                gt_data[view_path] = {
                    'matched_door2': door2_path,
                    'coordinates': []
                }
            
            # Store coordinate pairs
            for coord1 in entry['image1_coordinates']:
                coord2 = next(
                    (c for c in entry['image2_coordinates'] if c['number'] == coord1['number']),
                    None
                )
                
                if coord2:
                    gt_data[view_path]['coordinates'].append({
                        'point_num': coord1['number'],
                        'door2_pos': (coord1['x'], coord1['y']),
                        'view_pos': (coord2['x'], coord2['y'])
                    })
    
    return gt_data


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_matches_and_predictions(
    source_path: str,
    matches: List[Tuple[str, float]],
    predictions: Dict,
    ground_truth: Optional[Dict],
    output_path: str,
    view_type: str
):
    """Visualize image matches and coordinate predictions"""
    
    num_matches = len(matches)
    fig = plt.figure(figsize=(24, 6 * num_matches))
    
    # Load source image
    source_img = Image.open(source_path).convert('RGB')
    
    for i, (target_path, similarity) in enumerate(matches):
        # Load target image
        target_img = Image.open(target_path).convert('RGB')
        
        # Create subplot
        ax_source = plt.subplot(num_matches, 3, i * 3 + 1)
        ax_target = plt.subplot(num_matches, 3, i * 3 + 2)
        ax_overlay = plt.subplot(num_matches, 3, i * 3 + 3)
        
        # Show source
        ax_source.imshow(source_img)
        ax_source.set_title(f'{view_type.title()} View\n{Path(source_path).name}',
                           fontsize=12, fontweight='bold')
        ax_source.axis('off')
        
        # Show target
        ax_target.imshow(target_img)
        is_correct = False
        if ground_truth and ground_truth['matched_door2'] == target_path:
            is_correct = True
            title_color = 'green'
            title = f'Door2 View (MATCH ✓)\nSimilarity: {similarity:.3f}'
        else:
            title_color = 'red' if ground_truth else 'black'
            title = f'Door2 View (Rank #{i+1})\nSimilarity: {similarity:.3f}'
        
        ax_target.set_title(title, fontsize=12, fontweight='bold', color=title_color)
        ax_target.axis('off')
        
        # Show predictions if available
        ax_overlay.imshow(target_img)
        
        if target_path in predictions:
            preds = predictions[target_path]
            
            for pred in preds:
                # Plot prediction
                ax_overlay.plot(pred['pred_px'][0], pred['pred_px'][1],
                              'rx', markersize=15, markeredgewidth=3)
                
                # Plot ground truth if available
                if 'gt_px' in pred:
                    ax_overlay.plot(pred['gt_px'][0], pred['gt_px'][1],
                                  'go', markersize=12, markeredgewidth=2,
                                  markeredgecolor='white')
                    
                    # Draw arrow
                    ax_overlay.arrow(pred['gt_px'][0], pred['gt_px'][1],
                                   pred['pred_px'][0] - pred['gt_px'][0],
                                   pred['pred_px'][1] - pred['gt_px'][1],
                                   head_width=20, head_length=30,
                                   fc='orange', ec='orange', alpha=0.6, linewidth=2)
                    
                    error = pred.get('error_px', 0)
                    ax_overlay.text(pred['pred_px'][0], pred['pred_px'][1] - 30,
                                  f"#{pred['point_num']}\nErr: {error:.1f}px",
                                  fontsize=10, color='white', fontweight='bold',
                                  ha='center', va='bottom',
                                  bbox=dict(boxstyle='round,pad=0.3',
                                          facecolor='black', alpha=0.7))
        
        ax_overlay.set_title('Coordinate Predictions', fontsize=12, fontweight='bold')
        ax_overlay.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_view_with_matching(
    view_type: str,
    model_path: str,
    parent_dir: str,
    output_dir: str,
    top_k: int = 3,
    max_sources: Optional[int] = None
):
    """Process view with image matching first, then coordinate prediction"""
    
    print("\n" + "=" * 90)
    print(f"PROCESSING {view_type.upper()} VIEW WITH IMAGE MATCHING")
    print("USING PRETRAINED BACKBONE MODEL")
    print("=" * 90)
    
    if not os.path.exists(model_path):
        print(f"\n⚠️  WARNING: Model not found at {model_path}")
        return None
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize inference engine
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    inference = EnhancedFeatureMatcherInference(model_path, device=device)
    
    # Discover images
    print(f"\n{'=' * 70}")
    print("DISCOVERING IMAGES")
    print("=" * 70)
    
    source_images, target_images = discover_all_images(parent_dir, view_type)
    
    print(f"Found {len(source_images)} source ({view_type}) images")
    print(f"Found {len(target_images)} target (door2) images")
    
    if len(source_images) == 0 or len(target_images) == 0:
        print("\n⚠️  WARNING: No images found!")
        return None
    
    # Limit number of sources if specified
    if max_sources and len(source_images) > max_sources:
        print(f"\nLimiting to first {max_sources} source images for demo...")
        source_images = source_images[:max_sources]
    
    # Load ground truth for evaluation
    ground_truth = load_ground_truth_data(parent_dir, view_type)
    print(f"Loaded ground truth for {len(ground_truth)} source images")
    
    # Step 1: Find image matches
    matches = inference.matcher.find_best_matches(
        source_images,
        target_images,
        top_k=top_k
    )
    
    # Step 2: Evaluate matching accuracy
    print(f"\n{'=' * 70}")
    print("EVALUATING IMAGE MATCHING")
    print("=" * 70)
    
    correct_rank1 = 0
    correct_topk = 0
    
    for i, source_path in enumerate(source_images):
        if source_path not in ground_truth:
            continue
        
        gt_door2 = ground_truth[source_path]['matched_door2']
        matched_targets = [m[0] for m in matches[i]]
        
        if matched_targets[0] == gt_door2:
            correct_rank1 += 1
            correct_topk += 1
        elif gt_door2 in matched_targets:
            correct_topk += 1
    
    total_with_gt = len([s for s in source_images if s in ground_truth])
    
    rank1_acc = 0
    topk_acc = 0
    if total_with_gt > 0:
        rank1_acc = correct_rank1 / total_with_gt * 100
        topk_acc = correct_topk / total_with_gt * 100
        
        print(f"Matching Accuracy (on {total_with_gt} images with ground truth):")
        print(f"  Rank-1 (best match): {rank1_acc:.1f}% ({correct_rank1}/{total_with_gt})")
        print(f"  Top-{top_k}: {topk_acc:.1f}% ({correct_topk}/{total_with_gt})")
    
    # Step 3: Coordinate prediction
    print(f"\n{'=' * 70}")
    print("PREDICTING COORDINATES")
    print("=" * 70)
    
    all_predictions = {}
    all_errors = []
    
    for i, source_path in enumerate(source_images):
        print(f"\nProcessing source {i+1}/{len(source_images)}: {Path(source_path).name}")
        
        # Get ground truth coordinates if available
        gt_coords = ground_truth.get(source_path, {}).get('coordinates', [])
        
        if len(gt_coords) == 0:
            print("  No ground truth coordinates available, skipping...")
            continue
        
        # Get image dimensions
        with Image.open(source_path) as img:
            view_w, view_h = img.size
        
        # Predict for each matched target
        for rank, (target_path, similarity) in enumerate(matches[i][:top_k]):
            print(f"  Rank #{rank+1} match (similarity: {similarity:.3f}): {Path(target_path).name}")
            
            with Image.open(target_path) as img:
                door2_w, door2_h = img.size
            
            if target_path not in all_predictions:
                all_predictions[target_path] = []
            
            # Predict coordinates for each point
            for coord in gt_coords:
                # Source position (normalized)
                source_pos_norm = np.array([
                    coord['view_pos'][0] / view_w,
                    coord['view_pos'][1] / view_h
                ], dtype=np.float32)
                
                # Predict
                pred_pos_norm = inference.predict_coordinate(
                    source_path,
                    target_path,
                    source_pos_norm
                )
                
                # Convert to pixels
                pred_px = pred_pos_norm * np.array([door2_w, door2_h])
                gt_px = np.array(coord['door2_pos'])
                
                # Calculate error
                error = np.linalg.norm(pred_px - gt_px)
                all_errors.append(error)
                
                prediction = {
                    'point_num': coord['point_num'],
                    'pred_px': pred_px,
                    'gt_px': gt_px,
                    'error_px': error,
                    'source_path': source_path,
                    'rank': rank + 1,
                    'similarity': similarity
                }
                
                all_predictions[target_path].append(prediction)
                
                print(f"    Point #{coord['point_num']}: Error = {error:.2f} px")
        
        # Visualize this source with all its matches
        viz_output = os.path.join(output_dir, f'{Path(source_path).stem}_matches.png')
        
        source_predictions = {}
        for target_path, similarity in matches[i][:top_k]:
            if target_path in all_predictions:
                source_preds = [p for p in all_predictions[target_path] if p['source_path'] == source_path]
                if source_preds:
                    source_predictions[target_path] = source_preds
        
        visualize_matches_and_predictions(
            source_path,
            matches[i][:top_k],
            source_predictions,
            ground_truth.get(source_path),
            viz_output,
            view_type
        )
        
        print(f"  ✓ Visualization saved: {viz_output}")
    
    # Summary statistics
    if all_errors:
        all_errors = np.array(all_errors)
        
        print(f"\n{'=' * 70}")
        print("COORDINATE PREDICTION SUMMARY")
        print("=" * 70)
        print(f"Total predictions: {len(all_errors)}")
        print(f"Mean error: {all_errors.mean():.2f} ± {all_errors.std():.2f} px")
        print(f"Median error: {np.median(all_errors):.2f} px")
        print(f"90th percentile: {np.percentile(all_errors, 90):.2f} px")
        print(f"Max error: {all_errors.max():.2f} px")
        
        return {
            'view_type': view_type,
            'num_sources': len(source_images),
            'num_targets': len(target_images),
            'matching_rank1_acc': rank1_acc,
            'matching_topk_acc': topk_acc,
            'coord_error_mean': float(all_errors.mean()),
            'coord_error_std': float(all_errors.std()),
            'coord_error_median': float(np.median(all_errors)),
            'coord_error_90th': float(np.percentile(all_errors, 90)),
            'output_dir': output_dir
        }
    
    return None


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Pretrained Feature Matcher Inference with Image Matching'
    )
    parser.add_argument('--view', type=str, choices=['top', 'bottom', 'both'],
                       default='both', help='View to process')
    parser.add_argument('--model-top', type=str,
                       default='./models_feature_matcher_top_resnet34/feature_matcher_pretrained.pth',
                       help='Path to top view model')
    parser.add_argument('--model-bottom', type=str,
                       default='./models_feature_matcher_bottom_resnet34/feature_matcher_pretrained.pth',
                       help='Path to bottom view model')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Data directory')
    parser.add_argument('--output-dir', type=str,
                       default='./predictions_pretrained_with_matching',
                       help='Output directory')
    parser.add_argument('--top-k', type=int, default=3,
                       help='Number of top matches to retrieve')
    parser.add_argument('--max-sources', type=int, default=None,
                       help='Maximum number of source images to process (for demo)')
    
    args = parser.parse_args()
    
    print("=" * 90)
    print("PRETRAINED FEATURE MATCHER WITH IMAGE MATCHING - INFERENCE")
    print("=" * 90)
    
    results = []
    
    if args.view in ['top', 'both']:
        output_dir = os.path.join(args.output_dir, 'top')
        result = process_view_with_matching(
            'top',
            args.model_top,
            args.data_dir,
            output_dir,
            args.top_k,
            args.max_sources
        )
        if result:
            results.append(result)
    
    if args.view in ['bottom', 'both']:
        output_dir = os.path.join(args.output_dir, 'bottom')
        result = process_view_with_matching(
            'bottom',
            args.model_bottom,
            args.data_dir,
            output_dir,
            args.top_k,
            args.max_sources
        )
        if result:
            results.append(result)
    
    # Final summary
    print("\n" + "=" * 90)
    print("✓ PROCESSING COMPLETE!")
    print("=" * 90)
    
    for result in results:
        print(f"\n{result['view_type'].upper()} VIEW:")
        print(f"  Sources: {result['num_sources']}, Targets: {result['num_targets']}")
        print(f"  Image Matching:")
        print(f"    Rank-1: {result['matching_rank1_acc']:.1f}%")
        print(f"    Top-{args.top_k}: {result['matching_topk_acc']:.1f}%")
        print(f"  Coordinate Prediction:")
        print(f"    Error: {result['coord_error_mean']:.2f} ± {result['coord_error_std']:.2f} px")
        print(f"    Median: {result['coord_error_median']:.2f} px")
        print(f"    90th: {result['coord_error_90th']:.2f} px")
        print(f"  Output: {result['output_dir']}/")


if __name__ == '__main__':
    main()