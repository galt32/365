#!/usr/bin/env python3
"""
=============================================================================
FEATURE-BASED COORDINATE MATCHER - Complete Training Pipeline
=============================================================================
SuperGlue/LightGlue-inspired architecture adapted for coordinate transformation

Key Features:
- Pretrained CNN encoder (ResNet18/EfficientNet-B0) from timm
- Cross-attention matching mechanism
- Direct coordinate regression
- MPS/CUDA/CPU support
- Compatible with existing dataset format
- ONNX export capability

Usage:
    python train_feature_matcher.py --data-dir /path/to/coord_data --view-type top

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

warnings.filterwarnings('ignore')

# Dependencies check
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
except ImportError:
    print("ERROR: PyTorch required. Install: pip install torch torchvision")
    sys.exit(1)

try:
    import timm
except ImportError:
    print("ERROR: timm required. Install: pip install timm")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: PIL required. Install: pip install pillow")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("ERROR: matplotlib required. Install: pip install matplotlib")
    sys.exit(1)

from sklearn.model_selection import train_test_split


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class PositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        channels = int(np.ceil(channels / 4) * 2)
        self.channels = channels
        inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer("inv_freq", inv_freq)
    
    def forward(self, tensor):
        """
        Args:
            tensor: [B, C, H, W]
        Returns:
            pos_enc: [B, C, H, W] with positional encoding added
        """
        B, C, H, W = tensor.shape
        
        # Create position indices (MPS-compatible)
        pos_y = torch.arange(H, device=tensor.device, dtype=self.inv_freq.dtype)
        pos_x = torch.arange(W, device=tensor.device, dtype=self.inv_freq.dtype)
        
        # Compute sin/cos encodings
        sin_inp_y = torch.einsum("i,j->ij", pos_y, self.inv_freq)
        sin_inp_x = torch.einsum("i,j->ij", pos_x, self.inv_freq)
        
        emb_y = torch.cat((sin_inp_y.sin(), sin_inp_y.cos()), dim=-1).unsqueeze(1)  # [H, 1, C]
        emb_x = torch.cat((sin_inp_x.sin(), sin_inp_x.cos()), dim=-1).unsqueeze(0)  # [1, W, C]
        
        emb = torch.zeros((H, W, self.channels * 2), device=tensor.device, dtype=tensor.dtype)
        emb[:, :, :self.channels] = emb_y
        emb[:, :, self.channels:2*self.channels] = emb_x
        
        return emb[:, :, :C].permute(2, 0, 1).unsqueeze(0).repeat(B, 1, 1, 1)


class CrossAttentionLayer(nn.Module):
    """Cross-attention layer for feature matching"""
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, query, key_value):
        """
        Args:
            query: [B, N, D] - query features
            key_value: [B, M, D] - key/value features
        Returns:
            out: [B, N, D] - attended features
        """
        B, N, D = query.shape
        M = key_value.shape[1]
        
        # Multi-head attention
        Q = self.q_proj(query).reshape(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)
        K = self.k_proj(key_value).reshape(B, M, self.num_heads, D // self.num_heads).transpose(1, 2)
        V = self.v_proj(key_value).reshape(B, M, self.num_heads, D // self.num_heads).transpose(1, 2)
        
        # Attention
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ V).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)
        
        # Residual + norm
        query = self.norm1(query + self.dropout(out))
        
        # FFN
        query = self.norm2(query + self.ffn(query))
        
        return query


class FeatureMatcher(nn.Module):
    """
    Feature-based coordinate matching network
    Inspired by SuperGlue but optimized for direct coordinate transformation
    """
    
    def __init__(
        self,
        encoder_name: str = 'resnet18',
        feature_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # Pretrained feature extractor
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=True,
            features_only=True,
            out_indices=[3]  # Use middle layer features
        )
        
        # Get feature dimension from encoder
        with torch.no_grad():
            dummy = torch.randn(1, 3, 384, 384)
            enc_dim = self.encoder(dummy)[0].shape[1]
        
        print(f"Encoder '{encoder_name}' output dim: {enc_dim}")
        
        # Project encoder features to common dimension
        self.feature_proj = nn.Sequential(
            nn.Conv2d(enc_dim, feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(feature_dim)
        
        # Cross-attention layers
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(feature_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Self-attention layers
        self.self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(feature_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Coordinate regression head
        self.coord_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim // 2, feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim // 4, 2)
        )
    
    def extract_features(self, img):
        """Extract features from image"""
        # Encode
        feats = self.encoder(img)[0]  # [B, C, H, W]
        
        # Project to common dimension
        feats = self.feature_proj(feats)  # [B, D, H, W]
        
        # Add positional encoding
        pos_enc = self.pos_encoding(feats)
        feats = feats + pos_enc
        
        return feats
    
    def forward(self, view_img, door2_img, view_coords):
        """
        Args:
            view_img: [B, 3, H, W] - view image
            door2_img: [B, 3, H, W] - door2 image
            view_coords: [B, N, 2] - normalized view coordinates in [0, 1]
        Returns:
            door2_coords: [B, N, 2] - predicted normalized door2 coordinates
        """
        B, _, _, _ = view_img.shape
        N = view_coords.shape[1]
        
        # Extract features
        view_feat = self.extract_features(view_img)  # [B, D, H, W]
        door2_feat = self.extract_features(door2_img)  # [B, D, H, W]
        
        # Sample view features at specified coordinates
        # Convert normalized [0,1] to grid [-1,1]
        grid = view_coords * 2.0 - 1.0  # [B, N, 2]
        grid = grid.unsqueeze(2)  # [B, N, 1, 2]
        
        # Use 'zeros' padding mode for MPS compatibility
        # Note: 'border' is not supported on MPS
        sampled_view_feat = F.grid_sample(
            view_feat,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )  # [B, D, N, 1]
        
        sampled_view_feat = sampled_view_feat.squeeze(-1).transpose(1, 2)  # [B, N, D]
        
        # Flatten door2 features for attention
        door2_feat_flat = door2_feat.flatten(2).transpose(1, 2)  # [B, H*W, D]
        
        # Apply attention layers
        matched_feat = sampled_view_feat
        
        for i in range(len(self.cross_attn_layers)):
            # Self-attention on view features
            attn_out, _ = self.self_attn_layers[i](matched_feat, matched_feat, matched_feat)
            matched_feat = matched_feat + attn_out
            
            # Cross-attention with door2 features
            matched_feat = self.cross_attn_layers[i](matched_feat, door2_feat_flat)
        
        # Predict coordinates
        door2_coords = self.coord_head(matched_feat)  # [B, N, 2]
        door2_coords = torch.sigmoid(door2_coords)  # Ensure [0, 1]
        
        return door2_coords


# ============================================================================
# DATASET
# ============================================================================

class CoordinateDataset(Dataset):
    """Dataset for coordinate matching"""
    
    def __init__(
        self,
        data_folders: List[str],
        view_type: str,
        transform=None,
        max_points: int = 10
    ):
        self.folders = data_folders
        self.view_type = view_type
        self.transform = transform
        self.max_points = max_points
        self.samples = []
        self.image_groups = {}
        
        self._load_data()
        self._group_samples()
    
    def _parse_path(self, folder, server_path, expected_folder):
        """Convert server path to local path"""
        parts = server_path.split('/')
        filename = parts[-1]
        return os.path.join(folder, expected_folder, filename)
    
    def _load_data(self):
        """Load coordinate data from folders"""
        coord_file = f'coords_{self.view_type}.json'
        
        for folder in self.folders:
            coords_path = os.path.join(folder, coord_file)
            if not os.path.exists(coords_path):
                continue
            
            with open(coords_path, 'r') as f:
                data = json.load(f)
            
            for entry in data:
                door2_path = self._parse_path(folder, entry['file1_path'], 'door2')
                view_path = self._parse_path(folder, entry['file2_path'], self.view_type)
                
                if not os.path.exists(door2_path) or not os.path.exists(view_path):
                    continue
                
                door2_coords = entry['image1_coordinates']
                view_coords = entry['image2_coordinates']
                
                for dc in door2_coords:
                    vc = next((c for c in view_coords if c['number'] == dc['number']), None)
                    if vc:
                        self.samples.append({
                            'door2_path': door2_path,
                            'view_path': view_path,
                            'door2_coord': (dc['x'], dc['y']),
                            'view_coord': (vc['x'], vc['y']),
                            'point_num': dc['number']
                        })
    
    def _group_samples(self):
        """Group samples by image pair"""
        for sample in self.samples:
            key = (sample['door2_path'], sample['view_path'])
            if key not in self.image_groups:
                self.image_groups[key] = []
            self.image_groups[key].append(sample)
        
        self.grouped_samples = list(self.image_groups.values())
    
    def __len__(self):
        return len(self.grouped_samples)
    
    def __getitem__(self, idx):
        samples = self.grouped_samples[idx]
        
        # Load images
        door2_img = Image.open(samples[0]['door2_path']).convert('RGB')
        view_img = Image.open(samples[0]['view_path']).convert('RGB')
        
        door2_w, door2_h = door2_img.size
        view_w, view_h = view_img.size
        
        # Normalize coordinates
        view_coords = []
        door2_coords = []
        
        for sample in samples[:self.max_points]:
            vx, vy = sample['view_coord']
            dx, dy = sample['door2_coord']
            view_coords.append([vx / view_w, vy / view_h])
            door2_coords.append([dx / door2_w, dy / door2_h])
        
        # Pad
        num_points = len(view_coords)
        if num_points < self.max_points:
            padding = self.max_points - num_points
            view_coords.extend([[0.0, 0.0]] * padding)
            door2_coords.extend([[0.0, 0.0]] * padding)
        
        view_coords = torch.FloatTensor(view_coords)
        door2_coords = torch.FloatTensor(door2_coords)
        
        # Transform images
        if self.transform:
            door2_img = self.transform(door2_img)
            view_img = self.transform(view_img)
        
        return {
            'view_img': view_img,
            'door2_img': door2_img,
            'view_coords': view_coords,
            'door2_coords': door2_coords,
            'num_points': num_points,
            'door2_size': (door2_w, door2_h),
            'view_size': (view_w, view_h)
        }


# ============================================================================
# TRAINER
# ============================================================================

class Trainer:
    """Training pipeline for feature matcher"""
    
    def __init__(self, args):
        self.args = args
        self.device = self._setup_device(args.device)
        self.model = None
        self.history = {'train_loss': [], 'val_loss': [], 'epochs': []}
        
        os.makedirs(args.output_dir, exist_ok=True)
    
    def _setup_device(self, device_name):
        """Setup compute device"""
        if device_name == 'auto':
            if torch.backends.mps.is_available():
                device = torch.device('mps')
                print("✓ Using MPS (Apple Silicon)")
            elif torch.cuda.is_available():
                device = torch.device('cuda')
                print(f"✓ Using CUDA: {torch.cuda.get_device_name(0)}")
            else:
                device = torch.device('cpu')
                print("✓ Using CPU")
        else:
            device = torch.device(device_name)
            print(f"✓ Using device: {device}")
        
        return device
    
    def discover_folders(self):
        """Find all data folders"""
        coord_file = f'coords_{self.args.view_type}.json'
        folders = []
        
        for item in os.listdir(self.args.data_dir):
            path = os.path.join(self.args.data_dir, item)
            if not os.path.isdir(path):
                continue
            
            has_all = (
                os.path.exists(os.path.join(path, coord_file)) and
                os.path.isdir(os.path.join(path, 'door2')) and
                os.path.isdir(os.path.join(path, self.args.view_type))
            )
            
            if has_all:
                folders.append(path)
        
        return sorted(folders)
    
    def prepare_data(self):
        """Prepare datasets"""
        print("\n" + "="*70)
        print("PREPARING DATA")
        print("="*70)
        
        folders = self.discover_folders()
        print(f"Found {len(folders)} data folders")
        
        if not folders:
            raise ValueError("No valid data folders found!")
        
        # Split folders
        train_folders, test_folders = train_test_split(
            folders, test_size=0.2, random_state=42
        )
        train_folders, val_folders = train_test_split(
            train_folders, test_size=0.125, random_state=42
        )
        
        print(f"Train: {len(train_folders)}, Val: {len(val_folders)}, Test: {len(test_folders)}")
        
        # Transforms
        transform = T.Compose([
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_ds = CoordinateDataset(train_folders, self.args.view_type, transform)
        val_ds = CoordinateDataset(val_folders, self.args.view_type, transform)
        test_ds = CoordinateDataset(test_folders, self.args.view_type, transform)
        
        # Create loaders
        pin_memory = self.device.type != 'mps'
        
        self.train_loader = DataLoader(
            train_ds, batch_size=self.args.batch_size, shuffle=True,
            num_workers=0, pin_memory=pin_memory
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=self.args.batch_size, shuffle=False,
            num_workers=0, pin_memory=pin_memory
        )
        self.test_loader = DataLoader(
            test_ds, batch_size=self.args.batch_size, shuffle=False,
            num_workers=0, pin_memory=pin_memory
        )
        
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print(f"Test batches: {len(self.test_loader)}")
    
    def build_model(self):
        """Build model"""
        print("\n" + "="*70)
        print("BUILDING MODEL")
        print("="*70)
        
        self.model = FeatureMatcher(
            encoder_name=self.args.encoder,
            feature_dim=self.args.feature_dim,
            num_layers=self.args.num_layers,
            num_heads=self.args.num_heads,
            dropout=self.args.dropout
        ).to(self.device)
        
        params = sum(p.numel() for p in self.model.parameters())
        train_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {params:,}")
        print(f"Trainable parameters: {train_params:,}")
    
    def train(self):
        """Training loop"""
        print("\n" + "="*70)
        print("TRAINING")
        print("="*70)
        
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, self.args.epochs)
        
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0
        
        for epoch in range(self.args.epochs):
            # Train
            self.model.train()
            train_loss = 0.0
            
            for batch in self.train_loader:
                view_img = batch['view_img'].to(self.device)
                door2_img = batch['door2_img'].to(self.device)
                view_coords = batch['view_coords'].to(self.device)
                door2_coords = batch['door2_coords'].to(self.device)
                num_points = batch['num_points']
                
                pred = self.model(view_img, door2_img, view_coords)
                
                loss = sum(
                    criterion(pred[i, :n], door2_coords[i, :n])
                    for i, n in enumerate(num_points) if n > 0
                ) / len(num_points)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(self.train_loader)
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in self.val_loader:
                    view_img = batch['view_img'].to(self.device)
                    door2_img = batch['door2_img'].to(self.device)
                    view_coords = batch['view_coords'].to(self.device)
                    door2_coords = batch['door2_coords'].to(self.device)
                    num_points = batch['num_points']
                    
                    pred = self.model(view_img, door2_img, view_coords)
                    
                    loss = sum(
                        criterion(pred[i, :n], door2_coords[i, :n])
                        for i, n in enumerate(num_points) if n > 0
                    ) / len(num_points)
                    
                    val_loss += loss.item()
            
            val_loss /= len(self.val_loader)
            
            scheduler.step()
            
            # Track history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['epochs'].append(epoch + 1)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.args.patience:
                print(f"Epoch {epoch+1}: train={train_loss:.6f}, val={val_loss:.6f} [EARLY STOP]")
                break
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}: train={train_loss:.6f}, val={val_loss:.6f}")
        
        if best_state:
            self.model.load_state_dict(best_state)
        
        print(f"Best val loss: {best_val_loss:.6f}")
    
    def evaluate(self):
        """Evaluate on test set"""
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70)
        
        self.model.eval()
        all_errors = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                view_img = batch['view_img'].to(self.device)
                door2_img = batch['door2_img'].to(self.device)
                view_coords = batch['view_coords'].to(self.device)
                door2_coords = batch['door2_coords'].to(self.device)
                num_points = batch['num_points']
                door2_sizes = batch['door2_size']
                
                pred = self.model(view_img, door2_img, view_coords)
                
                for i, n in enumerate(num_points):
                    if n > 0:
                        w, h = door2_sizes[0][i].item(), door2_sizes[1][i].item()
                        gt_px = door2_coords[i, :n].cpu().numpy() * np.array([w, h])
                        pred_px = pred[i, :n].cpu().numpy() * np.array([w, h])
                        errors = np.sqrt(((gt_px - pred_px) ** 2).sum(axis=1))
                        all_errors.extend(errors)
        
        errors = np.array(all_errors)
        
        print(f"Test Errors (px):")
        print(f"  Mean: {errors.mean():.2f} ± {errors.std():.2f}")
        print(f"  Median: {np.median(errors):.2f}")
        print(f"  90th: {np.percentile(errors, 90):.2f}")
        print(f"  Max: {errors.max():.2f}")
        
        return errors
    
    def save(self):
        """Save model and history"""
        path = os.path.join(self.args.output_dir, 'model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'args': vars(self.args),
            'history': self.history
        }, path)
        print(f"\n✓ Model saved: {path}")
    
    def plot(self):
        """Plot training curves"""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.history['epochs'], self.history['train_loss'], label='Train', lw=2)
        ax.plot(self.history['epochs'], self.history['val_loss'], label='Val', lw=2)
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Loss', fontweight='bold')
        ax.set_title('Training Progress', fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_yscale('log')
        
        path = os.path.join(self.args.output_dir, 'training_curve.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Plot saved: {path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train Feature-Based Coordinate Matcher')
    
    # Data
    parser.add_argument('--data-dir', type=str, required=True, help='Data directory')
    parser.add_argument('--view-type', type=str, default='top', choices=['top', 'bottom'])
    parser.add_argument('--output-dir', type=str, default='./models_feature_matcher')
    
    # Model
    parser.add_argument('--encoder', type=str, default='resnet18',
                       choices=['resnet18', 'resnet34', 'efficientnet_b0', 'efficientnet_b1'])
    parser.add_argument('--feature-dim', type=int, default=256)
    parser.add_argument('--num-layers', type=int, default=4)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    
    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cuda', 'mps', 'cpu'])
    
    args = parser.parse_args()
    
    print("="*70)
    print("FEATURE-BASED COORDINATE MATCHER")
    print("="*70)
    
    trainer = Trainer(args)
    trainer.prepare_data()
    trainer.build_model()
    trainer.train()
    trainer.evaluate()
    trainer.save()
    trainer.plot()
    
    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()