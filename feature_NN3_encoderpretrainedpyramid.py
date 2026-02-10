#!/usr/bin/env python3
import numpy as np
import pickle
import json
import os
import sys
import argparse
import warnings
import time
from pathlib import Path
from typing import Dict, Tuple, List, Optional

warnings.filterwarnings('ignore')

# Check dependencies
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms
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

from sklearn.model_selection import train_test_split


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class AdaptiveWingLoss(nn.Module):
    """
    Adaptive Wing Loss - more robust to outliers than MSE
    
    Reference: "Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression"
    https://arxiv.org/abs/1904.07399
    
    Benefits:
    - Smooth gradient near ground truth
    - Robust to outliers
    - Better convergence than MSE for coordinate regression
    """
    
    def __init__(self, omega=14, theta=0.5, epsilon=1, alpha=2.1):
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha
        
    def forward(self, pred, target):
        """
        Args:
            pred: [B, 2] predicted normalized coordinates
            target: [B, 2] target normalized coordinates
        """
        delta = (pred - target).abs()
        
        A = self.omega * (1 / (1 + torch.pow(self.theta / self.epsilon, self.alpha - target))) * \
            (self.alpha - target) * torch.pow(self.theta / self.epsilon, self.alpha - target - 1) * \
            (1 / self.epsilon)
        C = self.theta * A - self.omega * torch.log(1 + torch.pow(self.theta / self.epsilon, self.alpha - target))
        
        loss = torch.where(
            delta < self.theta,
            self.omega * torch.log(1 + torch.pow(delta / self.epsilon, self.alpha - target)),
            A * delta - C
        )
        
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined loss: AdaptiveWingLoss + MSE
    
    Balances robustness (Wing) with direct regression (MSE)
    """
    
    def __init__(self, wing_weight=0.7, mse_weight=0.3):
        super().__init__()
        self.wing_loss = AdaptiveWingLoss()
        self.mse_loss = nn.MSELoss()
        self.wing_weight = wing_weight
        self.mse_weight = mse_weight
        
    def forward(self, pred, target):
        wing = self.wing_loss(pred, target)
        mse = self.mse_loss(pred, target)
        return self.wing_weight * wing + self.mse_weight * mse


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class MultiScaleFeatureExtractor(nn.Module):
    """
    Multi-scale CNN feature extractor with Feature Pyramid Network (FPN)
    
    Extracts features at multiple scales (p3, p4, p5) for better localization:
    - p3: 1/8 scale (high resolution, fine details)
    - p4: 1/16 scale (medium resolution)
    - p5: 1/32 scale (low resolution, semantic features)
    """
    
    def __init__(self, pretrained: bool = True, backbone: str = 'resnet34', freeze: bool = False):
        super().__init__()
        
        self.backbone_name = backbone
        
        # Load backbone
        if backbone == 'resnet18':
            resnet = models.resnet18(pretrained=pretrained)
            c2_channels, c3_channels, c4_channels, c5_channels = 64, 128, 256, 512
        elif backbone == 'resnet34':
            resnet = models.resnet34(pretrained=pretrained)
            c2_channels, c3_channels, c4_channels, c5_channels = 64, 128, 256, 512
        elif backbone == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
            c2_channels, c3_channels, c4_channels, c5_channels = 256, 512, 1024, 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Backbone layers
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1  # c2
        self.layer2 = resnet.layer2  # c3
        self.layer3 = resnet.layer3  # c4
        self.layer4 = resnet.layer4  # c5
        
        # FPN lateral connections (reduce channels to 256)
        self.fpn_dim = 256
        self.lateral5 = nn.Conv2d(c5_channels, self.fpn_dim, 1)
        self.lateral4 = nn.Conv2d(c4_channels, self.fpn_dim, 1)
        self.lateral3 = nn.Conv2d(c3_channels, self.fpn_dim, 1)
        
        # FPN output convolutions (smooth features)
        self.fpn_out5 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.fpn_out4 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.fpn_out3 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        
        # Freeze backbone if requested
        if freeze:
            self._freeze_backbone()
            print(f"  ❄️  Backbone frozen (only training FPN + attention + regressor)")
        
        print(f"✓ Loaded {backbone} with FPN (pretrained={pretrained}, frozen={freeze})")
        print(f"  FPN output dim: {self.fpn_dim} per scale")
        print(f"  Scales: p3 (1/8), p4 (1/16), p5 (1/32)")
    
    def _freeze_backbone(self):
        """Freeze ResNet backbone (not FPN layers)"""
        for param in self.conv1.parameters():
            param.requires_grad = False
        for param in self.bn1.parameters():
            param.requires_grad = False
        for param in self.layer1.parameters():
            param.requires_grad = False
        for param in self.layer2.parameters():
            param.requires_grad = False
        for param in self.layer3.parameters():
            param.requires_grad = False
        for param in self.layer4.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W]
        Returns:
            List of [p3, p4, p5] feature maps, each [B, 256, H', W']
        """
        # Bottom-up pathway (ResNet)
        c1 = self.relu(self.bn1(self.conv1(x)))
        c1 = self.maxpool(c1)
        c2 = self.layer1(c1)  # 1/4
        c3 = self.layer2(c2)  # 1/8
        c4 = self.layer3(c3)  # 1/16
        c5 = self.layer4(c4)  # 1/32
        
        # Top-down pathway (FPN)
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest')
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest')
        
        # Smooth with 3x3 conv
        p5 = self.fpn_out5(p5)
        p4 = self.fpn_out4(p4)
        p3 = self.fpn_out3(p3)
        
        return [p3, p4, p5]


class CrossAttentionMatcher(nn.Module):
    """Cross-attention module for feature matching"""
    
    def __init__(self, feature_dim: int, num_heads: int = 8):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        
        # Multi-head cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim)
        )
        
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        
    def forward(self, feat_src, feat_tgt):
        """
        Args:
            feat_src: Source features [B, N, C]
            feat_tgt: Target features [B, M, C]
        Returns:
            Matched features [B, N, C]
        """
        # Cross-attention: query from src, key/value from tgt
        attn_out, _ = self.cross_attn(
            query=feat_src,
            key=feat_tgt,
            value=feat_tgt
        )
        
        # Residual + norm
        feat_src = self.norm1(feat_src + attn_out)
        
        # FFN
        ffn_out = self.ffn(feat_src)
        feat_src = self.norm2(feat_src + ffn_out)
        
        return feat_src


class CoordinateRegressor(nn.Module):
    """Coordinate regression head"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)  # (x, y)
        )
    
    def forward(self, x):
        return self.head(x)


class ImprovedFeatureMatcherNet(nn.Module):
    """
    Improved feature-based coordinate matcher with:
    - Multi-scale FPN features
    - Larger sampling windows
    - Better architecture
    """
    
    def __init__(
        self,
        backbone: str = 'resnet34',
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_attention_layers: int = 2,
        num_heads: int = 8,
        regressor_hidden: int = 256,
        window_size: int = 15  # INCREASED from 3
    ):
        super().__init__()
        
        self.window_size = window_size
        
        # Multi-scale feature extractors (shared weights)
        self.encoder = MultiScaleFeatureExtractor(
            pretrained=pretrained, 
            backbone=backbone, 
            freeze=freeze_backbone
        )
        
        # Feature dimension from FPN
        feature_dim = self.encoder.fpn_dim * 3  # Concatenate p3, p4, p5
        
        # Cross-attention layers
        self.matchers = nn.ModuleList([
            CrossAttentionMatcher(feature_dim, num_heads)
            for _ in range(num_attention_layers)
        ])
        
        # Coordinate regressor
        self.regressor = CoordinateRegressor(feature_dim, regressor_hidden)
        
        print(f"✓ ImprovedFeatureMatcherNet initialized")
        print(f"  Backbone: {backbone}")
        print(f"  Multi-scale feature dim: {feature_dim} (256×3 scales)")
        print(f"  Sampling window: {window_size}×{window_size}")
        print(f"  Attention layers: {num_attention_layers}")
        print(f"  Attention heads: {num_heads}")
        if freeze_backbone:
            print(f"  Trainable: FPN + Attention + Regressor only")
    
    def _sample_multiscale_features(self, feat_pyramid, coords, B):
        """
        Sample features from multi-scale pyramid with larger window
        
        Args:
            feat_pyramid: List of [p3, p4, p5] feature maps
            coords: [B, 2] normalized coordinates
            B: batch size
        Returns:
            [B, window_size^2, feature_dim] sampled features
        """
        p3, p4, p5 = feat_pyramid
        C = p3.size(1)  # 256
        
        sampled_features = []
        
        for scale_idx, feat_map in enumerate([p3, p4, p5]):
            _, _, feat_h, feat_w = feat_map.shape
            
            # Convert normalized coords to feature map coords
            view_x = coords[:, 0] * feat_w  # [B]
            view_y = coords[:, 1] * feat_h  # [B]
            
            # Sample window
            scale_samples = []
            
            for b in range(B):
                cx = int(torch.clamp(view_x[b], 0, feat_w - 1).item())
                cy = int(torch.clamp(view_y[b], 0, feat_h - 1).item())
                
                # Extract window with padding
                half_win = self.window_size // 2
                y_start = cy - half_win
                y_end = cy + half_win + 1
                x_start = cx - half_win
                x_end = cx + half_win + 1
                
                # Calculate padding
                pad_top = max(0, -y_start)
                pad_bottom = max(0, y_end - feat_h)
                pad_left = max(0, -x_start)
                pad_right = max(0, x_end - feat_w)
                
                # Adjust window bounds
                y_start = max(0, y_start)
                y_end = min(feat_h, y_end)
                x_start = max(0, x_start)
                x_end = min(feat_w, x_end)
                
                window_feat = feat_map[b:b+1, :, y_start:y_end, x_start:x_end]  # [1, C, h, w]
                
                # Pad if necessary
                if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
                    window_feat = F.pad(
                        window_feat, 
                        (pad_left, pad_right, pad_top, pad_bottom), 
                        mode='replicate'
                    )
                
                # Now window_feat is [1, C, window_size, window_size]
                window_feat = window_feat.view(1, C, -1).permute(0, 2, 1)  # [1, window_size^2, C]
                scale_samples.append(window_feat)
            
            scale_features = torch.cat(scale_samples, dim=0)  # [B, window_size^2, C]
            sampled_features.append(scale_features)
        
        # Concatenate features from all scales
        # [B, window_size^2, C*3]
        multiscale_features = torch.cat(sampled_features, dim=2)
        
        return multiscale_features
    
    def forward(self, img_view, img_door2, view_coords):
        """
        Args:
            img_view: View image [B, 3, H, W]
            img_door2: Door2 image [B, 3, H, W]
            view_coords: Coordinates in view image [B, 2] (normalized)
        Returns:
            Predicted coordinates in door2 image [B, 2] (normalized)
        """
        B = img_view.size(0)
        
        # Extract multi-scale features
        feat_view_pyramid = self.encoder(img_view)    # [p3, p4, p5]
        feat_door2_pyramid = self.encoder(img_door2)  # [p3, p4, p5]
        
        # Flatten door2 features for attention
        feat_door2_flat = []
        for feat in feat_door2_pyramid:
            C, H, W = feat.size(1), feat.size(2), feat.size(3)
            feat_flat = feat.view(B, C, -1).permute(0, 2, 1)  # [B, H*W, C]
            feat_door2_flat.append(feat_flat)
        
        feat_door2_flat = torch.cat(feat_door2_flat, dim=2)  # [B, H1*W1+H2*W2+H3*W3, C*3]
        
        # Sample multi-scale features around view coordinates
        feat_view_local = self._sample_multiscale_features(
            feat_view_pyramid, 
            view_coords, 
            B
        )  # [B, window_size^2, C*3]
        
        # Cross-attention matching
        matched_feat = feat_view_local
        for matcher in self.matchers:
            matched_feat = matcher(matched_feat, feat_door2_flat)
        
        # Global pooling of matched features
        matched_feat = matched_feat.mean(dim=1)  # [B, C*3]
        
        # Regress coordinates
        pred_coords = self.regressor(matched_feat)  # [B, 2]
        
        # Apply sigmoid to ensure [0, 1] range
        pred_coords = torch.sigmoid(pred_coords)
        
        return pred_coords


# ============================================================================
# DATASET
# ============================================================================

class CoordinateDataset(Dataset):
    """Dataset for coordinate matching"""
    
    def __init__(
        self,
        data_folders: List[str],
        view_type: str,
        transform_view=None,
        transform_door2=None,
        max_samples: Optional[int] = None
    ):
        self.data_folders = data_folders
        self.view_type = view_type
        self.transform_view = transform_view
        self.transform_door2 = transform_door2
        
        self.samples = []
        self._load_data(max_samples)
    
    def _parse_server_path(self, server_path: str) -> Tuple[str, str]:
        parts = server_path.split('/')
        return parts[-2], parts[-1]
    
    def _load_data(self, max_samples: Optional[int]):
        coord_file = f'coords_{self.view_type}.json'
        
        for folder in self.data_folders:
            coords_path = os.path.join(folder, coord_file)
            if not os.path.exists(coords_path):
                continue
            
            with open(coords_path, 'r') as f:
                coords_data = json.load(f)
            
            for entry in coords_data:
                folder1, filename1 = self._parse_server_path(entry['file1_path'])
                folder2, filename2 = self._parse_server_path(entry['file2_path'])
                
                if folder1 != 'door2' or folder2 != self.view_type:
                    continue
                
                door2_path = os.path.join(folder, folder1, filename1)
                view_path = os.path.join(folder, folder2, filename2)
                
                if not os.path.exists(door2_path) or not os.path.exists(view_path):
                    continue
                
                # Get image dimensions
                try:
                    with Image.open(door2_path) as img:
                        door2_w, door2_h = img.size
                    with Image.open(view_path) as img:
                        view_w, view_h = img.size
                except:
                    continue
                
                image1_coords = entry['image1_coordinates']
                image2_coords = entry['image2_coordinates']
                
                for coord1 in image1_coords:
                    coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                    
                    if coord2 is not None:
                        self.samples.append({
                            'view_path': view_path,
                            'door2_path': door2_path,
                            'view_coord': np.array([coord2['x'] / view_w, coord2['y'] / view_h], dtype=np.float32),
                            'door2_coord': np.array([coord1['x'] / door2_w, coord1['y'] / door2_h], dtype=np.float32),
                            'view_dims': (view_w, view_h),
                            'door2_dims': (door2_w, door2_h),
                            'point_number': coord1['number']
                        })
                
                if max_samples and len(self.samples) >= max_samples:
                    break
            
            if max_samples and len(self.samples) >= max_samples:
                break
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"  Loaded {len(self.samples)} samples from {len(self.data_folders)} folders")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load images
        view_img = Image.open(sample['view_path']).convert('RGB')
        door2_img = Image.open(sample['door2_path']).convert('RGB')
        
        # Apply transforms
        if self.transform_view:
            view_img = self.transform_view(view_img)
        if self.transform_door2:
            door2_img = self.transform_door2(door2_img)
        
        return {
            'view_img': view_img,
            'door2_img': door2_img,
            'view_coord': torch.FloatTensor(sample['view_coord']),
            'door2_coord': torch.FloatTensor(sample['door2_coord']),
            'view_dims': sample['view_dims'],
            'door2_dims': sample['door2_dims'],
            'point_number': sample['point_number'],
            'view_path': sample['view_path'],
            'door2_path': sample['door2_path']
        }


# ============================================================================
# TRAINER
# ============================================================================

class ImprovedFeatureMatcherTrainer:
    """Training and evaluation with improvements"""
    
    def __init__(
        self,
        data_folders: List[str],
        view_type: str,
        output_dir: str,
        device: str = 'auto'
    ):
        self.data_folders = data_folders
        self.view_type = view_type
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        print(f"✓ Using device: {self.device}")
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': []
        }
    
    def prepare_data(self, val_split: float = 0.1, test_split: float = 0.2, max_samples: Optional[int] = None):
        """Load and split dataset"""
        print("\n" + "=" * 70)
        print(f"PREPARING DATASET ({self.view_type.upper()} VIEW)")
        print("=" * 70)
        
        # Load all data
        full_dataset = CoordinateDataset(
            self.data_folders,
            self.view_type,
            transform_view=self.transform,
            transform_door2=self.transform,
            max_samples=max_samples
        )
        
        print(f"Total samples: {len(full_dataset)}")
        
        # Split indices
        indices = list(range(len(full_dataset)))
        train_val_idx, test_idx = train_test_split(indices, test_size=test_split, random_state=42)
        val_ratio = val_split / (1 - test_split)
        train_idx, val_idx = train_test_split(train_val_idx, test_size=val_ratio, random_state=42)
        
        # Create subsets
        train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
        val_dataset = torch.utils.data.Subset(full_dataset, val_idx)
        test_dataset = torch.utils.data.Subset(full_dataset, test_idx)
        
        print(f"Train: {len(train_dataset)} samples")
        print(f"Val:   {len(val_dataset)} samples")
        print(f"Test:  {len(test_dataset)} samples")
        
        # Create dataloaders
        self.train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
        self.test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
        
        return self
    
    def build_model(
        self, 
        backbone: str = 'resnet34', 
        pretrained: bool = True, 
        freeze_backbone: bool = False,
        window_size: int = 15
    ):
        """Build improved model"""
        print("\n" + "=" * 70)
        print("BUILDING IMPROVED MODEL")
        print("=" * 70)
        
        self.model = ImprovedFeatureMatcherNet(
            backbone=backbone,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            num_attention_layers=2,
            num_heads=8,
            regressor_hidden=256,
            window_size=window_size
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\nModel parameters:")
        print(f"  Total: {total_params:,}")
        print(f"  Trainable: {trainable_params:,}")
        if freeze_backbone:
            frozen_params = total_params - trainable_params
            print(f"  Frozen: {frozen_params:,} ({frozen_params/total_params*100:.1f}%)")
        
        return self
    
    def train(
        self, 
        epochs: int = 200, 
        lr: float = 1e-4,
        use_wing_loss: bool = True,
        patience: int = 50
    ):
        """Train model with improved settings"""
        print("\n" + "=" * 70)
        print("TRAINING (IMPROVED)")
        print("=" * 70)
        print(f"Epochs: {epochs}, Learning rate: {lr}")
        print(f"Loss: {'AdaptiveWingLoss + MSE' if use_wing_loss else 'MSE only'}")
        print(f"Early stopping patience: {patience}")
        
        # Loss function
        if use_wing_loss:
            criterion = CombinedLoss(wing_weight=0.7, mse_weight=0.3)
            print("  Using CombinedLoss (70% Wing + 30% MSE)")
        else:
            criterion = nn.MSELoss()
            print("  Using MSE loss")
        
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0
        
        start_time = time.time()
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            
            for batch in self.train_loader:
                view_img = batch['view_img'].to(self.device)
                door2_img = batch['door2_img'].to(self.device)
                view_coord = batch['view_coord'].to(self.device)
                door2_coord = batch['door2_coord'].to(self.device)
                
                optimizer.zero_grad()
                
                pred_coord = self.model(view_img, door2_img, view_coord)
                loss = criterion(pred_coord, door2_coord)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(self.train_loader)
            
            # Validation
            self.model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for batch in self.val_loader:
                    view_img = batch['view_img'].to(self.device)
                    door2_img = batch['door2_img'].to(self.device)
                    view_coord = batch['view_coord'].to(self.device)
                    door2_coord = batch['door2_coord'].to(self.device)
                    
                    pred_coord = self.model(view_img, door2_img, view_coord)
                    loss = criterion(pred_coord, door2_coord)
                    
                    val_loss += loss.item()
            
            val_loss /= len(self.val_loader)
            
            scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['epochs'].append(epoch + 1)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
                patience_counter = 0
                improvement_marker = " ⭐"
            else:
                patience_counter += 1
                improvement_marker = ""
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}: train={train_loss:.6f}, val={val_loss:.6f}, "
                      f"best={best_val_loss:.6f}, patience={patience_counter}/{patience}{improvement_marker}")
            
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}")
                break
        
        # Load best state
        if best_state:
            self.model.load_state_dict(best_state)
        
        train_time = time.time() - start_time
        
        print(f"\n✓ Training completed in {train_time:.2f}s ({train_time/60:.1f} min)")
        print(f"  Best validation loss: {best_val_loss:.6f}")
        print(f"  Stopped at epoch: {len(self.history['epochs'])}")
        
        return self
    
    def evaluate(self, split: str = 'test'):
        """Evaluate on a split"""
        if split == 'test':
            loader = self.test_loader
        elif split == 'val':
            loader = self.val_loader
        elif split == 'train':
            loader = self.train_loader
        else:
            raise ValueError(f"Unknown split: {split}")
        
        self.model.eval()
        
        all_errors = []
        all_preds = []
        all_gts = []
        
        with torch.no_grad():
            for batch in loader:
                view_img = batch['view_img'].to(self.device)
                door2_img = batch['door2_img'].to(self.device)
                view_coord = batch['view_coord'].to(self.device)
                door2_coord = batch['door2_coord'].to(self.device)
                door2_dims = batch['door2_dims']
                
                pred_coord = self.model(view_img, door2_img, view_coord)
                
                # Calculate pixel errors
                for i in range(len(pred_coord)):
                    w, h = door2_dims[0][i].item(), door2_dims[1][i].item()
                    
                    pred_px = pred_coord[i].cpu().numpy() * np.array([w, h])
                    gt_px = door2_coord[i].cpu().numpy() * np.array([w, h])
                    
                    error = np.linalg.norm(pred_px - gt_px)
                    all_errors.append(error)
                    all_preds.append(pred_px)
                    all_gts.append(gt_px)
        
        all_errors = np.array(all_errors)
        
        print(f"\n{'='*70}")
        print(f"{split.upper()} SET EVALUATION")
        print(f"{'='*70}")
        print(f"  Mean Error:        {all_errors.mean():.2f} ± {all_errors.std():.2f} px")
        print(f"  Median Error:      {np.median(all_errors):.2f} px")
        print(f"  90th Percentile:   {np.percentile(all_errors, 90):.2f} px")
        print(f"  95th Percentile:   {np.percentile(all_errors, 95):.2f} px")
        print(f"  Max Error:         {all_errors.max():.2f} px")
        print(f"  Min Error:         {all_errors.min():.2f} px")
        
        # Accuracy at thresholds
        for threshold in [10, 25, 50, 100]:
            accuracy = (all_errors <= threshold).mean() * 100
            print(f"  Accuracy @ {threshold:3d}px:  {accuracy:.1f}%")
        
        return all_errors, all_preds, all_gts
    
    def save_model(self, path: Optional[str] = None):
        """Save PyTorch model"""
        if path is None:
            path = os.path.join(self.output_dir, 'improved_feature_matcher.pth')
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_type': 'ImprovedFeatureMatcherNet',
            'view_type': self.view_type,
            'window_size': self.model.window_size
        }, path)
        
        print(f"\n✓ Model saved: {path}")
        return path


# ============================================================================
# INFERENCE
# ============================================================================

class ImprovedFeatureMatcherInference:
    """Inference with improved trained model"""
    
    def __init__(self, model_path: str, device: str = 'auto'):
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        window_size = checkpoint.get('window_size', 15)
        
        self.model = ImprovedFeatureMatcherNet(window_size=window_size).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.view_type = checkpoint.get('view_type', 'unknown')
        
        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✓ Improved model loaded: {model_path}")
        print(f"  Device: {self.device}")
        print(f"  View type: {self.view_type}")
        print(f"  Window size: {window_size}×{window_size}")
    
    def predict(self, view_img_path: str, door2_img_path: str, view_x: float, view_y: float) -> Tuple[float, float]:
        """
        Predict door2 coordinates from view coordinates
        
        Args:
            view_img_path: Path to view image
            door2_img_path: Path to door2 image  
            view_x, view_y: Coordinates in view image (pixels)
            
        Returns:
            (door2_x, door2_y) in pixels
        """
        # Load images
        view_img = Image.open(view_img_path).convert('RGB')
        door2_img = Image.open(door2_img_path).convert('RGB')
        
        view_w, view_h = view_img.size
        door2_w, door2_h = door2_img.size
        
        # Normalize coordinates
        view_coord = torch.FloatTensor([view_x / view_w, view_y / view_h]).unsqueeze(0).to(self.device)
        
        # Transform images
        view_img_t = self.transform(view_img).unsqueeze(0).to(self.device)
        door2_img_t = self.transform(door2_img).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            pred_coord = self.model(view_img_t, door2_img_t, view_coord)
        
        # Denormalize
        pred_coord = pred_coord[0].cpu().numpy()
        door2_x = pred_coord[0] * door2_w
        door2_y = pred_coord[1] * door2_h
        
        return (door2_x, door2_y)


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_training_results(trainer, output_dir):
    """Plot training history with improvements"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves (log scale)
    ax1.plot(trainer.history['epochs'], trainer.history['train_loss'], 
            label='Training Loss', linewidth=2.5, color='#3498DB', marker='o', markersize=3)
    ax1.plot(trainer.history['epochs'], trainer.history['val_loss'], 
            label='Validation Loss', linewidth=2.5, color='#E74C3C', marker='s', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title('Training Progress (Log Scale)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    ax1.set_yscale('log')
    
    # Loss curves (linear scale)
    ax2.plot(trainer.history['epochs'], trainer.history['train_loss'], 
            label='Training Loss', linewidth=2.5, color='#3498DB', marker='o', markersize=3)
    ax2.plot(trainer.history['epochs'], trainer.history['val_loss'], 
            label='Validation Loss', linewidth=2.5, color='#E74C3C', marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax2.set_title('Training Progress (Linear Scale)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'improved_training_history.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Training history saved: {output_path}")


def plot_error_distribution(errors, output_dir, split_name='test'):
    """Plot error distribution"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    ax1.hist(errors, bins=50, color='#3498DB', alpha=0.7, edgecolor='black')
    ax1.axvline(errors.mean(), color='#E74C3C', linestyle='--', linewidth=2, 
                label=f'Mean: {errors.mean():.1f}px')
    ax1.axvline(np.median(errors), color='#27AE60', linestyle='--', linewidth=2,
                label=f'Median: {np.median(errors):.1f}px')
    ax1.set_xlabel('Error (pixels)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title(f'{split_name.upper()} Error Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # Cumulative distribution
    sorted_errors = np.sort(errors)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
    ax2.plot(sorted_errors, cumulative, linewidth=2.5, color='#3498DB')
    ax2.axhline(90, color='#E74C3C', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.axvline(np.percentile(errors, 90), color='#E74C3C', linestyle='--', linewidth=1.5,
                alpha=0.7, label=f'90th %ile: {np.percentile(errors, 90):.1f}px')
    ax2.set_xlabel('Error (pixels)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Percentage', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, f'{split_name}_error_distribution.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Error distribution saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def discover_data_folders(parent_dir: str, view_type: str) -> List[str]:
    """Discover data folders"""
    coord_file = f'coords_{view_type}.json'
    data_folders = []
    
    for item in os.listdir(parent_dir):
        item_path = os.path.join(parent_dir, item)
        if not os.path.isdir(item_path):
            continue
        
        has_coords = os.path.exists(os.path.join(item_path, coord_file))
        has_door2 = os.path.isdir(os.path.join(item_path, 'door2'))
        has_view = os.path.isdir(os.path.join(item_path, view_type))
        
        if has_coords and has_door2 and has_view:
            data_folders.append(item_path)
    
    return sorted(data_folders)


def main():
    parser = argparse.ArgumentParser(description='Improved Feature-Based Coordinate Matcher')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'inference'],
                       help='Mode: train or inference')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Parent directory containing data folders')
    parser.add_argument('--view-type', type=str, default='top', choices=['top', 'bottom'],
                       help='View type')
    parser.add_argument('--output-dir', type=str, default='./improved_models',
                       help='Output directory')
    parser.add_argument('--backbone', type=str, default='resnet34',
                       choices=['resnet18', 'resnet34', 'resnet50'],
                       help='Backbone architecture')
    parser.add_argument('--freeze-backbone', action='store_true',
                       help='Freeze backbone weights (only train FPN + attention + regressor)')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Training epochs (default: 200)')
    parser.add_argument('--patience', type=int, default=50,
                       help='Early stopping patience (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--window-size', type=int, default=15,
                       help='Sampling window size (default: 15)')
    parser.add_argument('--no-wing-loss', action='store_true',
                       help='Use MSE only (disable AdaptiveWingLoss)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device: auto, cuda, mps, cpu')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Max samples to use (for testing)')
    
    # Inference args
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to trained model (for inference)')
    parser.add_argument('--view-img', type=str, default=None,
                       help='View image path (for inference)')
    parser.add_argument('--door2-img', type=str, default=None,
                       help='Door2 image path (for inference)')
    parser.add_argument('--view-x', type=float, default=None,
                       help='View X coordinate (for inference)')
    parser.add_argument('--view-y', type=float, default=None,
                       help='View Y coordinate (for inference)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("=" * 70)
        print("IMPROVED FEATURE-BASED COORDINATE MATCHER - TRAINING")
        print("=" * 70)
        print("\n🚀 IMPROVEMENTS:")
        print("  ✓ Multi-scale FPN features (p3, p4, p5)")
        print(f"  ✓ AdaptiveWingLoss {'+ MSE' if not args.no_wing_loss else 'disabled (MSE only)'}")
        print(f"  ✓ {args.window_size}×{args.window_size} sampling window")
        print(f"  ✓ Extended training ({args.epochs} epochs, patience={args.patience})")
        
        # Discover data folders
        print(f"\nScanning: {args.data_dir}")
        data_folders = discover_data_folders(args.data_dir, args.view_type)
        
        if len(data_folders) == 0:
            print(f"ERROR: No valid data folders found!")
            sys.exit(1)
        
        print(f"Found {len(data_folders)} data folders:")
        for folder in data_folders:
            print(f"  • {os.path.basename(folder)}")
        
        # Create trainer
        trainer = ImprovedFeatureMatcherTrainer(
            data_folders=data_folders,
            view_type=args.view_type,
            output_dir=args.output_dir,
            device=args.device
        )
        
        # Prepare data
        trainer.prepare_data(max_samples=args.max_samples)
        
        # Build model
        trainer.build_model(
            backbone=args.backbone, 
            pretrained=True, 
            freeze_backbone=args.freeze_backbone,
            window_size=args.window_size
        )
        
        # Train
        trainer.train(
            epochs=args.epochs, 
            lr=args.lr,
            use_wing_loss=not args.no_wing_loss,
            patience=args.patience
        )
        
        # Evaluate
        print("\n" + "=" * 70)
        print("EVALUATION")
        print("=" * 70)
        
        train_errors, _, _ = trainer.evaluate('train')
        val_errors, _, _ = trainer.evaluate('val')
        test_errors, _, _ = trainer.evaluate('test')
        
        # Save model
        model_path = trainer.save_model()
        
        # Plot
        plot_training_results(trainer, args.output_dir)
        plot_error_distribution(test_errors, args.output_dir, 'test')
        
        # Save summary
        summary = {
            'view_type': args.view_type,
            'backbone': args.backbone,
            'window_size': args.window_size,
            'use_wing_loss': not args.no_wing_loss,
            'epochs_trained': len(trainer.history['epochs']),
            'best_val_loss': float(min(trainer.history['val_loss'])),
            'test_error_mean': float(test_errors.mean()),
            'test_error_std': float(test_errors.std()),
            'test_error_median': float(np.median(test_errors)),
            'test_error_90th': float(np.percentile(test_errors, 90)),
            'test_error_95th': float(np.percentile(test_errors, 95)),
            'test_error_max': float(test_errors.max()),
            'test_error_min': float(test_errors.min())
        }
        
        with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Model saved: {model_path}")
        print(f"\n📊 FINAL TEST RESULTS:")
        print(f"  Mean Error:  {summary['test_error_mean']:.2f} ± {summary['test_error_std']:.2f} px")
        print(f"  Median:      {summary['test_error_median']:.2f} px")
        print(f"  90th %ile:   {summary['test_error_90th']:.2f} px")
        
    elif args.mode == 'inference':
        print("=" * 70)
        print("IMPROVED FEATURE-BASED COORDINATE MATCHER - INFERENCE")
        print("=" * 70)
        
        if not args.model_path:
            print("ERROR: --model-path required for inference")
            sys.exit(1)
        
        if not all([args.view_img, args.door2_img, args.view_x is not None, args.view_y is not None]):
            print("ERROR: --view-img, --door2-img, --view-x, --view-y required for inference")
            sys.exit(1)
        
        # Load model
        inferencer = ImprovedFeatureMatcherInference(args.model_path, device=args.device)
        
        # Predict
        door2_x, door2_y = inferencer.predict(
            args.view_img,
            args.door2_img,
            args.view_x,
            args.view_y
        )
        
        print(f"\n✓ Prediction:")
        print(f"  Input:  ({args.view_x:.1f}, {args.view_y:.1f}) in view image")
        print(f"  Output: ({door2_x:.1f}, {door2_y:.1f}) in door2 image")


if __name__ == '__main__':
    main()