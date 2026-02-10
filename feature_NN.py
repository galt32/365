#!/usr/bin/env python3
"""
=============================================================================
LIGHTWEIGHT FEATURE-BASED COORDINATE MATCHER
Inspired by SuperGlue & LoFTR for Coordinate Transformation
=============================================================================

This implements a lightweight feature matching approach for coordinate
transformation between two camera views (top/bottom -> door2).

Key Features:
- CNN backbone for local feature extraction
- Cross-attention mechanism for feature matching (like SuperGlue)
- Direct coordinate regression
- Much lighter than full SuperGlue/LoFTR
- Trainable on your existing dataset
- ONNX export support

Architecture:
1. Feature Extraction: Lightweight ResNet-style CNN for both images
2. Feature Enhancement: Self-attention layers
3. Cross-Matching: Cross-attention between view features
4. Coordinate Prediction: Regression head with positional encoding

Author: Claude
Date: 2025
=============================================================================
"""

import numpy as np
import pickle
import json
import os
import sys
import argparse
import warnings
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import time
import tqdm
warnings.filterwarnings('ignore')

# Check dependencies
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    print("ERROR: PyTorch required. Install: pip install torch torchvision")
    sys.exit(1)

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    print("ERROR: ONNX required. Install: pip install onnx onnxruntime")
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
    import cv2
except ImportError:
    print("ERROR: PIL and OpenCV required. Install: pip install pillow opencv-python")
    sys.exit(1)

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================================
# POSITIONAL ENCODING (FROM TRANSFORMERS)
# ============================================================================

class PositionalEncoding2D(nn.Module):
    """2D positional encoding for image features"""
    
    def __init__(self, channels: int, height: int, width: int):
        super().__init__()
        self.channels = channels
        self.height = height
        self.width = width
        
        # Create positional encoding
        pe = torch.zeros(channels, height, width)
        
        y_pos = torch.arange(height).unsqueeze(1).float()
        x_pos = torch.arange(width).unsqueeze(0).float()
        
        div_term = torch.exp(torch.arange(0, channels, 2).float() * 
                            -(np.log(10000.0) / channels))
        
        # Encode Y position
        if channels >= 2:
            pe[0::2, :, :] = torch.sin(y_pos * div_term.unsqueeze(1)).unsqueeze(2)
            pe[1::2, :, :] = torch.cos(y_pos * div_term.unsqueeze(1)).unsqueeze(2)
        
        # Encode X position (offset by half channels)
        half = channels // 2
        if half >= 2:
            pe[0::2, :, :] += torch.sin(x_pos * div_term[:half].unsqueeze(0)).unsqueeze(0)
            pe[1::2, :, :] += torch.cos(x_pos * div_term[:half].unsqueeze(0)).unsqueeze(0)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        """Add positional encoding to input tensor"""
        return x + self.pe[:, :, :x.size(2), :x.size(3)]


# ============================================================================
# ATTENTION MODULES (SIMPLIFIED SUPERGLUE-STYLE)
# ============================================================================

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
        """
        Args:
            x: [B, N, D] tensor
        Returns:
            [B, N, D] tensor
        """
        B, N, D = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, D]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        
        # Combine heads
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        
        return out


class CrossAttention(nn.Module):
    """Cross-attention between two feature sets (like SuperGlue)"""
    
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
        """
        Cross attention from x1 to x2
        Args:
            x1: [B, N1, D] - query features
            x2: [B, N2, D] - key/value features
        Returns:
            [B, N1, D] - attended features
        """
        B, N1, D = x1.shape
        N2 = x2.shape[1]
        
        # Q from x1, K and V from x2
        q = self.q_proj(x1).reshape(B, N1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x2).reshape(B, N2, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x2).reshape(B, N2, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Cross attention
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention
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
        """
        Args:
            x: [B, N, D] - features to update
            context: [B, M, D] - context features
        """
        # Self-attention
        x = x + self.self_attn(self.norm1(x))
        
        # Cross-attention
        x = x + self.cross_attn(self.norm2(x), context)
        
        # FFN
        x = x + self.ffn(self.norm3(x))
        
        return x


# ============================================================================
# CNN FEATURE EXTRACTOR (LIGHTWEIGHT RESNET-STYLE)
# ============================================================================

class ResidualBlock(nn.Module):
    """Simple residual block"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class FeatureExtractor(nn.Module):
    """Lightweight CNN for extracting image features"""
    
    def __init__(self, in_channels: int = 3, feature_dim: int = 128):
        super().__init__()
        
        # Initial conv
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, feature_dim, 2, stride=2)
        
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        layers = []
        
        # Downsample if needed
        if stride != 1 or in_channels != out_channels:
            layers.append(nn.Conv2d(in_channels, out_channels, 1, stride=stride))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
        
        # Add residual blocks
        for _ in range(num_blocks):
            layers.append(ResidualBlock(out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] - input image
        Returns:
            [B, D, H', W'] - feature map
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        return x


# ============================================================================
# COMPLETE FEATURE MATCHER NETWORK
# ============================================================================

class FeatureCoordMatcher(nn.Module):
    """
    Feature-based coordinate matcher inspired by SuperGlue
    
    Pipeline:
    1. Extract features from both images using CNN
    2. Extract features around query point in source image
    3. Use cross-attention to match with target image features
    4. Predict target coordinates
    """
    
    def __init__(
        self,
        feature_dim: int = 128,
        num_attention_layers: int = 4,
        num_heads: int = 4,
        patch_size: int = 32
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.patch_size = patch_size
        
        # Feature extractors (shared weights for both images)
        self.feature_extractor = FeatureExtractor(in_channels=3, feature_dim=feature_dim)
        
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
            nn.Linear(feature_dim // 2, 2)  # (x, y) coordinates
        )
        
    def extract_patch_features(self, feature_map, positions, patch_size=7):
        """
        Extract features around specific positions
        
        Args:
            feature_map: [B, D, H, W]
            positions: [B, 2] - (x, y) positions in normalized coords [0,1]
            patch_size: size of patch to extract
            
        Returns:
            [B, patch_size*patch_size, D]
        """
        B, D, H, W = feature_map.shape
        
        # Convert normalized positions to feature map coordinates
        x = (positions[:, 0] * W).long()
        y = (positions[:, 1] * H).long()
        
        # Clamp to valid range
        x = torch.clamp(x, patch_size//2, W - patch_size//2 - 1)
        y = torch.clamp(y, patch_size//2, H - patch_size//2 - 1)
        
        # Extract patches
        patches = []
        for b in range(B):
            x_start = x[b] - patch_size // 2
            y_start = y[b] - patch_size // 2
            
            patch = feature_map[b, :, y_start:y_start+patch_size, x_start:x_start+patch_size]
            patch = patch.flatten(1).t()  # [patch_size*patch_size, D]
            patches.append(patch)
        
        return torch.stack(patches, dim=0)  # [B, patch_size*patch_size, D]
    
    def forward(self, source_img, target_img, source_pos):
        """
        Args:
            source_img: [B, 3, H1, W1] - source view image (top/bottom)
            target_img: [B, 3, H2, W2] - target view image (door2)
            source_pos: [B, 2] - normalized query position in source image [0,1]
            
        Returns:
            predicted_pos: [B, 2] - predicted normalized position in target image
        """
        # Extract features from both images
        source_features = self.feature_extractor(source_img)  # [B, D, H1', W1']
        target_features = self.feature_extractor(target_img)  # [B, D, H2', W2']
        
        # Extract patch around query point in source
        source_patch = self.extract_patch_features(source_features, source_pos)  # [B, P*P, D]
        
        # Flatten target features
        B, D, H, W = target_features.shape
        target_flat = target_features.flatten(2).transpose(1, 2)  # [B, H*W, D]
        
        # Apply attention layers (query from source, context from target)
        query_features = source_patch
        for layer in self.attention_layers:
            query_features = layer(query_features, target_flat)
        
        # Global pooling of query features
        query_global = query_features.mean(dim=1)  # [B, D]
        
        # Predict coordinates
        pred_coords = self.coord_head(query_global)  # [B, 2]
        
        # Apply sigmoid to keep in [0, 1] range
        pred_coords = torch.sigmoid(pred_coords)
        
        return pred_coords


# ============================================================================
# DATASET LOADER
# ============================================================================

class CoordDataset(Dataset):
    """Dataset for coordinate transformation with images"""
    
    def __init__(
        self,
        data_folders: List[str],
        view_type: str,
        transform=None,
        image_size: Tuple[int, int] = (256, 256)
    ):
        self.data_folders = data_folders
        self.view_type = view_type
        self.coord_file = f'coords_{view_type}.json'
        self.transform = transform
        self.image_size = image_size
        
        self.samples = []
        self._load_data()
    
    def _parse_server_path(self, server_path: str) -> Tuple[str, str]:
        """Extract folder name and filename from server path"""
        parts = server_path.split('/')
        return parts[-2], parts[-1]
    
    def _load_image(self, path: str) -> np.ndarray:
        """Load and resize image"""
        img = Image.open(path).convert('RGB')
        img = img.resize(self.image_size, Image.BILINEAR)
        img = np.array(img).astype(np.float32) / 255.0
        return img
    
    def _load_data(self):
        """Load all coordinate pairs from folders"""
        for folder in self.data_folders:
            coords_file = os.path.join(folder, self.coord_file)
            
            if not os.path.exists(coords_file):
                continue
            
            with open(coords_file, 'r') as f:
                coords_data = json.load(f)
            
            for entry in coords_data:
                server_file1_path = entry['file1_path']  # door2
                server_file2_path = entry['file2_path']  # top/bottom
                
                folder1, filename1 = self._parse_server_path(server_file1_path)
                folder2, filename2 = self._parse_server_path(server_file2_path)
                
                if folder1 != 'door2' or folder2 != self.view_type:
                    continue
                
                door2_path = os.path.join(folder, folder1, filename1)
                view_path = os.path.join(folder, folder2, filename2)
                
                if not os.path.exists(door2_path) or not os.path.exists(view_path):
                    continue
                
                # Get image dimensions
                with Image.open(door2_path) as img:
                    door2_w, door2_h = img.size
                with Image.open(view_path) as img:
                    view_w, view_h = img.size
                
                # Process coordinate pairs
                image1_coords = entry['image1_coordinates']
                image2_coords = entry['image2_coordinates']
                
                for coord1 in image1_coords:
                    coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                    
                    if coord2 is not None:
                        self.samples.append({
                            'door2_path': door2_path,
                            'view_path': view_path,
                            'door2_pos': np.array([coord1['x'] / door2_w, coord1['y'] / door2_h], dtype=np.float32),
                            'view_pos': np.array([coord2['x'] / view_w, coord2['y'] / view_h], dtype=np.float32),
                            'door2_dims': (door2_w, door2_h),
                            'view_dims': (view_w, view_h)
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load images
        view_img = self._load_image(sample['view_path'])
        door2_img = self._load_image(sample['door2_path'])
        
        # Convert to CHW format
        view_img = torch.from_numpy(view_img).permute(2, 0, 1)
        door2_img = torch.from_numpy(door2_img).permute(2, 0, 1)
        
        return {
            'source_img': view_img,
            'target_img': door2_img,
            'source_pos': torch.from_numpy(sample['view_pos']),
            'target_pos': torch.from_numpy(sample['door2_pos']),
            'door2_dims': sample['door2_dims'],
            'view_dims': sample['view_dims']
        }


# ============================================================================
# TRAINER
# ============================================================================

class FeatureMatcherTrainer:
    """Training pipeline for feature-based coordinate matcher"""
    
    def __init__(
        self,
        data_folders: List[str],
        view_type: str,
        output_dir: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.data_folders = data_folders
        self.view_type = view_type
        self.output_dir = output_dir
        self.device = device
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': []
        }
    
    def prepare_data(
        self,
        batch_size: int = 16,
        val_split: float = 0.1,
        test_split: float = 0.2,
        image_size: Tuple[int, int] = (256, 256)
    ):
        """Prepare data loaders"""
        print("\n" + "=" * 70)
        print("PREPARING DATA")
        print("=" * 70)
        
        # Create full dataset
        full_dataset = CoordDataset(
            self.data_folders,
            self.view_type,
            image_size=image_size
        )
        
        total_samples = len(full_dataset)
        print(f"Total samples: {total_samples}")
        
        if total_samples == 0:
            raise ValueError("No samples found in dataset!")
        
        # Split dataset
        train_size = int((1 - val_split - test_split) * total_samples)
        val_size = int(val_split * total_samples)
        test_size = total_samples - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        print(f"Train: {len(train_dataset)} samples")
        print(f"Val:   {len(val_dataset)} samples")
        print(f"Test:  {len(test_dataset)} samples")
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        return self
    
    def train(
        self,
        epochs: int = 100,
        lr: float = 1e-4,
        feature_dim: int = 128,
        num_attention_layers: int = 4
    ):
        """Train the model"""
        print("\n" + "=" * 70)
        print("TRAINING FEATURE-BASED COORDINATE MATCHER")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {lr}")
        print(f"Feature dim: {feature_dim}")
        print(f"Attention layers: {num_attention_layers}")
        
        # Initialize model
        self.model = FeatureCoordMatcher(
            feature_dim=feature_dim,
            num_attention_layers=num_attention_layers,
            num_heads=4
        ).to(self.device)
        
        # Count parameters
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model parameters: {num_params:,}")
        
        # Optimizer and scheduler
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        best_state = None
        patience = 0
        max_patience = 20
        
        print("\nTraining progress:")
        print("-" * 70)
        
        start_time = time.time()
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            for batch in tqdm.tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            #for batch in self.train_loader:
                source_img = batch['source_img'].to(self.device)
                target_img = batch['target_img'].to(self.device)
                source_pos = batch['source_pos'].to(self.device)
                target_pos = batch['target_pos'].to(self.device)
                
                optimizer.zero_grad()
                
                pred_pos = self.model(source_img, target_img, source_pos)
                loss = criterion(pred_pos, target_pos)
                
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
                    source_img = batch['source_img'].to(self.device)
                    target_img = batch['target_img'].to(self.device)
                    source_pos = batch['source_pos'].to(self.device)
                    target_pos = batch['target_pos'].to(self.device)
                    
                    pred_pos = self.model(source_img, target_img, source_pos)
                    loss = criterion(pred_pos, target_pos)
                    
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
                patience = 0
            else:
                patience += 1
            
            if patience >= max_patience:
                print(f"Epoch {epoch+1:3d}: train={train_loss:.6f}, val={val_loss:.6f} [EARLY STOP]")
                break
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}: train={train_loss:.6f}, val={val_loss:.6f}, best={best_val_loss:.6f}")
        
        # Load best state
        if best_state:
            self.model.load_state_dict(best_state)
        
        train_time = time.time() - start_time
        
        print("-" * 70)
        print(f"Training completed in {train_time:.2f}s")
        print(f"Best validation loss: {best_val_loss:.6f}")
        
        return self
    
    def evaluate(self, split='test'):
        """Evaluate model"""
        if split == 'test':
            loader = self.test_loader
        elif split == 'val':
            loader = self.val_loader
        else:
            loader = self.train_loader
        
        self.model.eval()
        
        all_preds = []
        all_targets = []
        all_dims = []
        
        with torch.no_grad():
            for batch in loader:
                source_img = batch['source_img'].to(self.device)
                target_img = batch['target_img'].to(self.device)
                source_pos = batch['source_pos'].to(self.device)
                target_pos = batch['target_pos'].to(self.device)
                
                pred_pos = self.model(source_img, target_img, source_pos)
                
                all_preds.append(pred_pos.cpu().numpy())
                all_targets.append(target_pos.cpu().numpy())
                all_dims.append(batch['door2_dims'])
        
        preds = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Calculate pixel errors
        errors_px = []
        for i in range(len(preds)):
            dims = all_dims[i // len(self.test_loader.dataset)]
            pred_px = preds[i] * np.array([dims[0][0], dims[1][0]])
            target_px = targets[i] * np.array([dims[0][0], dims[1][0]])
            error = np.linalg.norm(pred_px - target_px)
            errors_px.append(error)
        
        errors_px = np.array(errors_px)
        
        # Calculate metrics
        mse = mean_squared_error(targets, preds)
        mae = mean_absolute_error(targets, preds)
        rmse = np.sqrt(mse)
        
        metrics = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'pixel_error_mean': errors_px.mean(),
            'pixel_error_std': errors_px.std(),
            'pixel_error_median': np.median(errors_px),
            'pixel_error_90th': np.percentile(errors_px, 90),
            'pixel_error_max': errors_px.max()
        }
        
        print(f"\n{split.upper()} SET EVALUATION:")
        print(f"  Pixel Error: {metrics['pixel_error_mean']:.2f} ± {metrics['pixel_error_std']:.2f} px")
        print(f"  Median: {metrics['pixel_error_median']:.2f} px")
        print(f"  90th percentile: {metrics['pixel_error_90th']:.2f} px")
        print(f"  MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}")
        
        return metrics, preds, targets
    
    def save_model(self, path: str = None):
        """Save PyTorch model"""
        if path is None:
            path = os.path.join(self.output_dir, 'feature_matcher.pth')
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'feature_dim': self.model.feature_dim,
                'patch_size': self.model.patch_size
            },
            'history': self.history
        }, path)
        
        print(f"✓ Model saved: {path}")
        return path
    
    def export_onnx(self, path: str = None):
        """Export to ONNX"""
        if path is None:
            path = os.path.join(self.output_dir, 'feature_matcher.onnx')
        
        print("\n" + "=" * 70)
        print("EXPORTING TO ONNX")
        print("=" * 70)
        
        self.model.eval()
        
        # Dummy inputs
        dummy_source = torch.randn(1, 3, 256, 256).to(self.device)
        dummy_target = torch.randn(1, 3, 256, 256).to(self.device)
        dummy_pos = torch.randn(1, 2).to(self.device)
        
        torch.onnx.export(
            self.model,
            (dummy_source, dummy_target, dummy_pos),
            path,
            export_params=True,
            opset_version=12,
            do_constant_folding=True,
            input_names=['source_img', 'target_img', 'source_pos'],
            output_names=['pred_pos'],
            dynamic_axes={
                'source_img': {0: 'batch_size'},
                'target_img': {0: 'batch_size'},
                'source_pos': {0: 'batch_size'},
                'pred_pos': {0: 'batch_size'}
            }
        )
        
        print(f"✓ ONNX model saved: {path}")
        
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  Model size: {size_mb:.2f} MB")
        
        return path


# ============================================================================
# FOLDER DISCOVERY
# ============================================================================

def discover_data_folders(parent_dir: str, view_type: str) -> List[str]:
    """Discover data folders containing coordinate data"""
    if not os.path.exists(parent_dir):
        return []
    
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


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Feature-Based Coordinate Matcher (SuperGlue-inspired)'
    )
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Parent directory containing data folders')
    parser.add_argument('--view', type=str, choices=['top', 'bottom'], required=True,
                       help='View type to process')
    parser.add_argument('--output', type=str, default='./models_feature_matcher',
                       help='Output directory')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--feature-dim', type=int, default=128,
                       help='Feature dimension')
    parser.add_argument('--attention-layers', type=int, default=4,
                       help='Number of attention layers')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Input image size')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("FEATURE-BASED COORDINATE MATCHER")
    print("Inspired by SuperGlue & LoFTR")
    print("=" * 70)
    print(f"Data directory: {args.data_dir}")
    print(f"View type: {args.view}")
    print(f"Output: {args.output}")
    
    # Discover data folders
    print(f"\nScanning for data folders...")
    data_folders = discover_data_folders(args.data_dir, args.view)
    
    if len(data_folders) == 0:
        print(f"ERROR: No data folders found in {args.data_dir}")
        sys.exit(1)
    
    print(f"Found {len(data_folders)} data folders:")
    for folder in data_folders:
        print(f"  • {os.path.basename(folder)}")
    
    # Initialize trainer
    output_dir = f"{args.output}_{args.view}"
    trainer = FeatureMatcherTrainer(
        data_folders,
        args.view,
        output_dir,
        device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    )
    
    # Prepare data
    trainer.prepare_data(
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size)
    )
    
    # Train
    trainer.train(
        epochs=args.epochs,
        lr=args.lr,
        feature_dim=args.feature_dim,
        num_attention_layers=args.attention_layers
    )
    
    # Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)
    
    train_metrics, _, _ = trainer.evaluate('train')
    val_metrics, _, _ = trainer.evaluate('val')
    test_metrics, _, _ = trainer.evaluate('test')
    
    # Save model
    trainer.save_model()
    
    # Export ONNX
    trainer.export_onnx()
    
    # Save summary
    summary = {
        'model': 'FeatureCoordMatcher',
        'architecture': 'CNN + Cross-Attention (SuperGlue-inspired)',
        'view_type': args.view,
        'training': {
            'epochs': len(trainer.history['epochs']),
            'final_train_loss': float(trainer.history['train_loss'][-1]),
            'final_val_loss': float(trainer.history['val_loss'][-1])
        },
        'metrics': {
            'train': {k: float(v) for k, v in train_metrics.items()},
            'val': {k: float(v) for k, v in val_metrics.items()},
            'test': {k: float(v) for k, v in test_metrics.items()}
        }
    }
    
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Files saved in {output_dir}/:")
    print("  • feature_matcher.pth - PyTorch model")
    print("  • feature_matcher.onnx - ONNX model")
    print("  • summary.json - Performance metrics")
    
    print(f"\n🎯 FINAL RESULTS ({args.view.upper()} VIEW):")
    print(f"  Train Error: {train_metrics['pixel_error_mean']:.2f} ± {train_metrics['pixel_error_std']:.2f} px")
    print(f"  Val Error:   {val_metrics['pixel_error_mean']:.2f} ± {val_metrics['pixel_error_std']:.2f} px")
    print(f"  Test Error:  {test_metrics['pixel_error_mean']:.2f} ± {test_metrics['pixel_error_std']:.2f} px")


if __name__ == '__main__':
    main()