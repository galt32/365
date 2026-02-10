#!/usr/bin/env python3
"""
=============================================================================
FEATURE-BASED COORDINATE MATCHER - INFERENCE
=============================================================================
Use trained feature matcher model for coordinate prediction visualization

Author: Claude
Date: 2025
=============================================================================
"""

import numpy as np
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import warnings

warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("ERROR: PyTorch required. Install: pip install torch")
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

# Import model architecture from training script
sys.path.insert(0, os.path.dirname(__file__))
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
# CONFIGURATION
# ============================================================================

# Model paths
MODEL_PATH_TOP = './models_feature_matcher_top/feature_matcher.pth'
MODEL_PATH_BOTTOM = './models_feature_matcher_bottom/feature_matcher.pth'

# Data directory
PARENT_DIRECTORY = '/Users/ng/Downloads/coords7 2/coords7/coord_data/'

# Output directory
OUTPUT_DIR_BASE = './predictions_feature_matcher'

# Number of samples to visualize
NUM_SAMPLES_TO_VISUALIZE = 20

# Image size (must match training)
IMAGE_SIZE = 256


# ============================================================================
# INFERENCE ENGINE
# ============================================================================

class FeatureMatcherInference:
    """Inference engine for trained feature matcher"""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get model config
        config = checkpoint.get('model_config', {})
        feature_dim = config.get('feature_dim', 128)
        
        # Initialize model
        self.model = FeatureCoordMatcher(
            feature_dim=feature_dim,
            num_attention_layers=4,
            num_heads=4
        ).to(device)
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Model loaded: {model_path}")
        print(f"  Device: {device}")
        print(f"  Feature dim: {feature_dim}")
    
    def load_and_preprocess_image(self, path: str) -> torch.Tensor:
        """Load and preprocess image"""
        img = Image.open(path).convert('RGB')
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        return img.unsqueeze(0)
    
    def predict(
        self,
        source_img_path: str,
        target_img_path: str,
        source_pos: np.ndarray
    ) -> np.ndarray:
        """
        Predict target position
        
        Args:
            source_img_path: Path to source image
            target_img_path: Path to target image
            source_pos: Normalized position [x, y] in [0, 1]
            
        Returns:
            Predicted normalized position [x, y] in [0, 1]
        """
        # Load images
        source_img = self.load_and_preprocess_image(source_img_path).to(self.device)
        target_img = self.load_and_preprocess_image(target_img_path).to(self.device)
        
        # Prepare position
        source_pos_t = torch.from_numpy(source_pos).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            pred_pos = self.model(source_img, target_img, source_pos_t)
        
        return pred_pos.cpu().numpy()[0]


# ============================================================================
# DATA LOADER
# ============================================================================

class InferenceDataLoader:
    """Load data for inference"""
    
    def __init__(self, folders: List[str], view_type: str):
        self.folders = folders
        self.view_type = view_type
        self.coord_file = f'coords_{view_type}.json'
        self.samples = []
    
    def _parse_server_path(self, server_path: str) -> Tuple[str, str]:
        parts = server_path.split('/')
        return parts[-2], parts[-1]
    
    def load_all_data(self):
        """Load all coordinate pairs"""
        print("\n" + "=" * 70)
        print(f"LOADING DATA ({self.view_type.upper()} VIEW)")
        print("=" * 70)
        
        for folder in self.folders:
            coords_file = os.path.join(folder, self.coord_file)
            
            if not os.path.exists(coords_file):
                continue
            
            print(f"Processing: {os.path.basename(folder)}")
            
            with open(coords_file, 'r') as f:
                coords_data = json.load(f)
            
            for entry in coords_data:
                server_file1_path = entry['file1_path']
                server_file2_path = entry['file2_path']
                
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
                
                # Process coordinates
                image1_coords = entry['image1_coordinates']
                image2_coords = entry['image2_coordinates']
                
                for coord1 in image1_coords:
                    coord2 = next((c for c in image2_coords if c['number'] == coord1['number']), None)
                    
                    if coord2 is not None:
                        sample = {
                            'door2_path': door2_path,
                            'view_path': view_path,
                            'door2_pos_norm': np.array([coord1['x'] / door2_w, coord1['y'] / door2_h]),
                            'view_pos_norm': np.array([coord2['x'] / view_w, coord2['y'] / view_h]),
                            'door2_pos_px': np.array([coord1['x'], coord1['y']]),
                            'view_pos_px': np.array([coord2['x'], coord2['y']]),
                            'door2_dims': (door2_w, door2_h),
                            'view_dims': (view_w, view_h),
                            'frame_name': Path(filename1).stem,
                            'point_number': coord1['number']
                        }
                        
                        self.samples.append(sample)
        
        print(f"\nTotal samples loaded: {len(self.samples)}")
        return self.samples


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_predictions(
    samples: List[Dict],
    predictions: List[np.ndarray],
    output_dir: str,
    view_type: str
):
    """Visualize predictions vs ground truth"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print(f"GENERATING VISUALIZATIONS ({view_type.upper()} VIEW)")
    print("=" * 70)
    
    # Calculate errors
    errors_px = []
    for i, sample in enumerate(samples):
        pred_px = predictions[i] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
        gt_px = sample['door2_pos_px']
        error = np.linalg.norm(pred_px - gt_px)
        errors_px.append(error)
    
    errors_px = np.array(errors_px)
    
    print(f"Prediction Errors:")
    print(f"  Mean: {errors_px.mean():.2f} px")
    print(f"  Std: {errors_px.std():.2f} px")
    print(f"  Median: {np.median(errors_px):.2f} px")
    print(f"  90th percentile: {np.percentile(errors_px, 90):.2f} px")
    print(f"  Max: {errors_px.max():.2f} px")
    
    # Group by image
    image_groups = {}
    for i, sample in enumerate(samples):
        key = sample['door2_path']
        if key not in image_groups:
            image_groups[key] = []
        image_groups[key].append((i, sample))
    
    print(f"\nGenerating visualizations for {len(image_groups)} unique images...")
    
    # Visualize each image
    for img_idx, (door2_path, sample_list) in enumerate(image_groups.items()):
        if img_idx >= NUM_SAMPLES_TO_VISUALIZE and NUM_SAMPLES_TO_VISUALIZE is not None:
            break
        
        # Load images
        try:
            door2_img = Image.open(door2_path).convert('RGB')
            view_img = Image.open(sample_list[0][1]['view_path']).convert('RGB')
        except Exception as e:
            print(f"Error loading images: {e}")
            continue
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Door2 view
        ax_door2 = axes[0]
        ax_door2.imshow(door2_img)
        
        total_error = 0
        for sample_idx, sample in sample_list:
            pred_px = predictions[sample_idx] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
            gt_px = sample['door2_pos_px']
            point_num = sample['point_number']
            error = errors_px[sample_idx]
            total_error += error
            
            # Ground truth (green)
            ax_door2.plot(gt_px[0], gt_px[1], 'go', markersize=15,
                         markeredgewidth=2, markeredgecolor='white',
                         label='GT' if sample_idx == sample_list[0][0] else '')
            
            # Prediction (red)
            ax_door2.plot(pred_px[0], pred_px[1], 'rx', markersize=15,
                         markeredgewidth=3,
                         label='Predicted' if sample_idx == sample_list[0][0] else '')
            
            # Arrow
            ax_door2.arrow(gt_px[0], gt_px[1],
                          pred_px[0] - gt_px[0], pred_px[1] - gt_px[1],
                          head_width=20, head_length=30, fc='orange', ec='orange',
                          alpha=0.6, linewidth=2)
            
            # Label
            ax_door2.text(gt_px[0], gt_px[1] - 30, f'#{point_num}\n{error:.1f}px',
                         fontsize=10, color='white', fontweight='bold',
                         ha='center', va='bottom',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        avg_error = total_error / len(sample_list)
        ax_door2.set_title(f'Door2 View - Predictions vs GT\nAvg Error: {avg_error:.2f} px',
                          fontsize=14, fontweight='bold')
        ax_door2.legend(loc='upper right', fontsize=12)
        ax_door2.axis('off')
        
        # View image
        ax_view = axes[1]
        ax_view.imshow(view_img)
        
        for sample_idx, sample in sample_list:
            view_px = sample['view_pos_px']
            point_num = sample['point_number']
            
            ax_view.plot(view_px[0], view_px[1], 'bo', markersize=15,
                        markeredgewidth=2, markeredgecolor='white')
            
            ax_view.text(view_px[0], view_px[1] - 30, f'#{point_num}',
                        fontsize=10, color='white', fontweight='bold',
                        ha='center', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.7))
        
        ax_view.set_title(f'{view_type.title()} View - Input Points',
                         fontsize=14, fontweight='bold')
        ax_view.axis('off')
        
        # Save
        frame_name = sample_list[0][1]['frame_name']
        output_path = os.path.join(output_dir, f'{frame_name}_prediction.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved: {os.path.basename(output_path)} (Avg error: {avg_error:.2f} px)")
    
    # Summary plot
    create_summary_plot(samples, predictions, errors_px, output_dir, view_type)


def create_summary_plot(
    samples: List[Dict],
    predictions: List[np.ndarray],
    errors_px: np.ndarray,
    output_dir: str,
    view_type: str
):
    """Create summary statistics plot"""
    
    print("\nCreating summary plot...")
    
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # Error distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(errors_px, bins=50, color='#3498DB', edgecolor='black', alpha=0.7)
    ax1.axvline(errors_px.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {errors_px.mean():.2f} px')
    ax1.axvline(np.median(errors_px), color='green', linestyle='--', linewidth=2,
                label=f'Median: {np.median(errors_px):.2f} px')
    ax1.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Prediction Error Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3, axis='y')
    
    # Cumulative error
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_errors = np.sort(errors_px)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
    ax2.plot(sorted_errors, cumulative, linewidth=2.5, color='#2ECC71')
    ax2.axvline(np.percentile(errors_px, 50), color='orange', linestyle='--',
                linewidth=2, label=f'50%: {np.percentile(errors_px, 50):.2f} px')
    ax2.axvline(np.percentile(errors_px, 90), color='red', linestyle='--',
                linewidth=2, label=f'90%: {np.percentile(errors_px, 90):.2f} px')
    ax2.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Percentage (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, np.percentile(errors_px, 98))
    
    # X coordinate accuracy
    ax3 = fig.add_subplot(gs[0, 2])
    gt_x = np.array([s['door2_pos_px'][0] for s in samples])
    pred_x = np.array([predictions[i][0] * s['door2_dims'][0] for i, s in enumerate(samples)])
    ax3.scatter(gt_x, pred_x, alpha=0.5, s=30, c=errors_px, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(errors_px, 95), edgecolors='black', linewidth=0.3)
    max_x = max(gt_x.max(), pred_x.max())
    ax3.plot([0, max_x], [0, max_x], 'r--', linewidth=2, label='Perfect')
    ax3.set_xlabel('Ground Truth X (px)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Predicted X (px)', fontsize=12, fontweight='bold')
    ax3.set_title('X Coordinate Prediction', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(alpha=0.3)
    ax3.set_aspect('equal', adjustable='box')
    
    # Y coordinate accuracy
    ax4 = fig.add_subplot(gs[1, 0])
    gt_y = np.array([s['door2_pos_px'][1] for s in samples])
    pred_y = np.array([predictions[i][1] * s['door2_dims'][1] for i, s in enumerate(samples)])
    ax4.scatter(gt_y, pred_y, alpha=0.5, s=30, c=errors_px, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(errors_px, 95), edgecolors='black', linewidth=0.3)
    max_y = max(gt_y.max(), pred_y.max())
    ax4.plot([0, max_y], [0, max_y], 'r--', linewidth=2, label='Perfect')
    ax4.set_xlabel('Ground Truth Y (px)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted Y (px)', fontsize=12, fontweight='bold')
    ax4.set_title('Y Coordinate Prediction', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(alpha=0.3)
    ax4.set_aspect('equal', adjustable='box')
    
    # Error by point
    ax5 = fig.add_subplot(gs[1, 1])
    point_numbers = [s['point_number'] for s in samples]
    unique_points = sorted(set(point_numbers))
    point_errors = [errors_px[[i for i, s in enumerate(samples) if s['point_number'] == p]].mean()
                    for p in unique_points]
    ax5.bar(unique_points, point_errors, color='#E74C3C', edgecolor='black', alpha=0.7)
    ax5.set_xlabel('Point Number', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Average Error (px)', fontsize=12, fontweight='bold')
    ax5.set_title('Error by Point Number', fontsize=14, fontweight='bold')
    ax5.grid(alpha=0.3, axis='y')
    
    # Statistics
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary_text = f"""
╔═══════════════════════════════════════╗
║   FEATURE MATCHER PERFORMANCE         ║
║   View: {view_type.upper():^28s} ║
║   Architecture: CNN + Attention       ║
╚═══════════════════════════════════════╝

📊 DATASET
   • Total Samples: {len(samples)}
   • Unique Images: {len(set(s['door2_path'] for s in samples))}

🎯 PIXEL ERRORS
   • Mean: {errors_px.mean():.2f} ± {errors_px.std():.2f} px
   • Median: {np.median(errors_px):.2f} px
   • Min: {errors_px.min():.2f} px
   • Max: {errors_px.max():.2f} px
   
📈 PERCENTILES
   • 50th: {np.percentile(errors_px, 50):.2f} px
   • 75th: {np.percentile(errors_px, 75):.2f} px
   • 90th: {np.percentile(errors_px, 90):.2f} px
   • 95th: {np.percentile(errors_px, 95):.2f} px

🖼️  IMAGE INFO
   • Door2: {samples[0]['door2_dims'][0]} x {samples[0]['door2_dims'][1]} px
   • {view_type.title()}: {samples[0]['view_dims'][0]} x {samples[0]['view_dims'][1]} px
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0',
                      alpha=0.8, edgecolor='#333333', linewidth=2))
    
    fig.suptitle(f'Feature-Based Coordinate Matcher - Results ({view_type.upper()} View)',
                 fontsize=18, fontweight='bold', y=0.98)
    
    output_path = os.path.join(output_dir, 'summary_statistics.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Summary plot saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def process_view(view_type: str, model_path: str):
    """Process a single view type"""
    
    print("\n" + "=" * 90)
    print(f"PROCESSING {view_type.upper()} VIEW")
    print("=" * 90)
    
    if not os.path.exists(model_path):
        print(f"\n⚠️  WARNING: Model not found at {model_path}")
        print(f"Skipping {view_type} view...")
        return None
    
    # Discover data
    data_folders = discover_data_folders(PARENT_DIRECTORY, view_type)
    
    if len(data_folders) == 0:
        print(f"\n⚠️  WARNING: No data folders found!")
        return None
    
    print(f"\nFound {len(data_folders)} data folders:")
    for folder in data_folders:
        print(f"  • {os.path.basename(folder)}")
    
    # Load model
    print(f"\n{'=' * 70}")
    print("LOADING MODEL")
    print("=" * 70)
    
    inference = FeatureMatcherInference(model_path, device = 'mps' if torch.backends.mps.is_available() else 'cpu')
    
    # Load data
    loader = InferenceDataLoader(data_folders, view_type)
    samples = loader.load_all_data()
    
    if len(samples) == 0:
        print(f"\n⚠️  WARNING: No samples found!")
        return None
    
    # Run inference
    print("\nRunning inference...")
    predictions = []
    
    for i, sample in enumerate(samples):
        pred = inference.predict(
            sample['view_path'],
            sample['door2_path'],
            sample['view_pos_norm']
        )
        predictions.append(pred)
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(samples)} samples...")
    
    print(f"✓ Generated {len(predictions)} predictions")
    
    # Visualize
    output_dir = f"{OUTPUT_DIR_BASE}_{view_type}"
    visualize_predictions(samples, predictions, output_dir, view_type)
    
    # Calculate metrics
    errors_px = []
    for i, sample in enumerate(samples):
        pred_px = predictions[i] * np.array([sample['door2_dims'][0], sample['door2_dims'][1]])
        gt_px = sample['door2_pos_px']
        error = np.linalg.norm(pred_px - gt_px)
        errors_px.append(error)
    
    errors_px = np.array(errors_px)
    
    return {
        'view_type': view_type,
        'num_samples': len(samples),
        'error_mean': float(errors_px.mean()),
        'error_std': float(errors_px.std()),
        'error_median': float(np.median(errors_px)),
        'error_90th': float(np.percentile(errors_px, 90)),
        'output_dir': output_dir
    }


def main():
    import argparse

    # Declare globals before any use inside this function to avoid
    # 'name used prior to global declaration' SyntaxError when the
    # globals are referenced in parser defaults.
    global PARENT_DIRECTORY, MODEL_PATH_TOP, MODEL_PATH_BOTTOM

    parser = argparse.ArgumentParser(description='Feature Matcher Inference')
    parser.add_argument('--view', type=str, choices=['top', 'bottom', 'both'],
                       default='both', help='View to process')
    parser.add_argument('--model-top', type=str, default=MODEL_PATH_TOP,
                       help='Path to top view model')
    parser.add_argument('--model-bottom', type=str, default=MODEL_PATH_BOTTOM,
                       help='Path to bottom view model')
    parser.add_argument('--data-dir', type=str, default=PARENT_DIRECTORY,
                       help='Data directory')

    args = parser.parse_args()

    # Override globals
    PARENT_DIRECTORY = args.data_dir
    MODEL_PATH_TOP = args.model_top
    MODEL_PATH_BOTTOM = args.model_bottom
    
    print("=" * 90)
    print("FEATURE-BASED COORDINATE MATCHER - INFERENCE")
    print("=" * 90)
    
    results = []
    
    if args.view in ['top', 'both']:
        result = process_view('top', MODEL_PATH_TOP)
        if result:
            results.append(result)
    
    if args.view in ['bottom', 'both']:
        result = process_view('bottom', MODEL_PATH_BOTTOM)
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "=" * 90)
    print("✓ INFERENCE COMPLETE!")
    print("=" * 90)
    
    for result in results:
        print(f"\n{result['view_type'].upper()} VIEW:")
        print(f"  Samples: {result['num_samples']}")
        print(f"  Error: {result['error_mean']:.2f} ± {result['error_std']:.2f} px")
        print(f"  Median: {result['error_median']:.2f} px")
        print(f"  90th: {result['error_90th']:.2f} px")
        print(f"  Output: {result['output_dir']}/")


if __name__ == '__main__':
    main()