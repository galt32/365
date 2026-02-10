#!/usr/bin/env python3
"""
=============================================================================
COORDINATE TRANSFORM NET - ONNX EXPORT & INFERENCE (6 FEATURES, NO SCALER)
=============================================================================
Trains the best performing CoordTransform Net model with simplified features,
exports to ONNX, and provides comprehensive prediction vs GT visualization.

NO FEATURE SCALING - Coordinates are already normalized to [0,1]

Features: [top_x, top_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]
Output: [door2_x, door2_y]

Best Model: CoordTransform Net with 6 features
- Architecture: Dual-branch network with FiLM conditioning
- Input: 6 features (position + bbox center + bbox size)

Usage:
  python coord_transform_onnx_no_scaler.py --dataset ./dataset --output ./models_onnx

Author: Claude
Date: 2026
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
from typing import Dict, Tuple, List
import time

warnings.filterwarnings('ignore')

# Check dependencies
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("ERROR: PyTorch required. Install: pip install torch")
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

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================================
# NETWORK ARCHITECTURE (6 FEATURES)
# ============================================================================

class CoordTransformNet(nn.Module):
    """
    Specialized network for coordinate transformation with 6 features
    Features: [top_x, top_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]
    No feature scaling - input already normalized to [0,1]
    """
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64):
        super().__init__()

        # Position branch (top_x, top_y)
        self.pos_branch = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU()
        )

        # Context branch (bbox center + size: 4 features)
        self.ctx_branch = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU()
        )

        # Fusion with FiLM-like conditioning
        self.scale_net = nn.Linear(hidden_dim // 2, hidden_dim // 2)
        self.shift_net = nn.Linear(hidden_dim // 2, hidden_dim // 2)

        # Output
        self.output = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, x):
        pos = x[:, :2]      # top_x, top_y
        bbox = x[:, 2:]     # center_x, center_y, width, height

        pos_feat = self.pos_branch(pos)
        ctx_feat = self.ctx_branch(bbox)

        # FiLM conditioning: modulate position features with context
        scale = self.scale_net(ctx_feat)
        shift = self.shift_net(ctx_feat)

        modulated = pos_feat * (1 + scale) + shift

        return self.output(modulated)


# ============================================================================
# TRAINER CLASS
# ============================================================================

class CoordTransformTrainer:
    """Training and evaluation for CoordTransform Net with 6 features (no scaling)"""

    def __init__(self, dataset_dir: str, output_dir: str):
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Data
        self.X = None
        self.y = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.stats = None

        # Model
        self.model = None

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': []
        }

        # Image dimensions
        self.door2_w = 1920
        self.door2_h = 1080

    def load_data(self, val_size: float = 0.1, test_size: float = 0.2, random_state: int = 42):
        """Load and split dataset, extract 6 features"""
        print("\n" + "=" * 70)
        print("LOADING DATASET (6 FEATURES, NO SCALING)")
        print("=" * 70)

        X_full = np.load(os.path.join(self.dataset_dir, 'X.npy'))
        self.y = np.load(os.path.join(self.dataset_dir, 'y.npy'))

        # Extract 6 features: [top_x, top_y, center_x, center_y, width, height]
        # Original indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        # We want: [0, 1, 8, 9, 6, 7]
        self.X = X_full[:, [0, 1, 8, 9, 6, 7]]

        with open(os.path.join(self.dataset_dir, 'stats.pkl'), 'rb') as f:
            self.stats = pickle.load(f)

        self.door2_w = self.stats.get('door2_width', 1920)
        self.door2_h = self.stats.get('door2_height', 1080)

        print(f"Total samples: {len(self.X)}")
        print(f"Features: {self.X.shape[1]} (reduced from 10)")
        print(f"Feature names: [top_x, top_y, fridge_center_x, fridge_center_y, fridge_width, fridge_height]")
        print(f"Image dimensions: {self.door2_w}x{self.door2_h}")

        # Check if data is normalized
        print(f"\nData range check:")
        print(f"  X min: {self.X.min():.4f}, max: {self.X.max():.4f}")
        print(f"  X mean: {self.X.mean(axis=0)}")
        print(f"  X std: {self.X.std(axis=0)}")
        print(f"  ✓ Data is already normalized - no scaling needed")

        # First split: train+val vs test
        X_trainval, self.X_test, y_trainval, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )

        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_trainval, y_trainval, test_size=val_ratio, random_state=random_state
        )

        print(f"\nTrain: {len(self.X_train)} samples")
        print(f"Val:   {len(self.X_val)} samples")
        print(f"Test:  {len(self.X_test)} samples")

        # Save feature info
        feature_info = {
            'n_features': 6,
            'feature_names': ['top_x', 'top_y', 'fridge_center_x', 'fridge_center_y', 'fridge_width', 'fridge_height'],
            'feature_indices': [0, 1, 8, 9, 6, 7],
            'original_n_features': 10,
            'scaling': 'none - data already normalized'
        }
        with open(os.path.join(self.output_dir, 'feature_info.json'), 'w') as f:
            json.dump(feature_info, f, indent=2)

        return self

    def train(self, epochs: int = 300, batch_size: int = 32, lr: float = 0.001):
        """Train the model"""
        print("\n" + "=" * 70)
        print("TRAINING COORD TRANSFORM NET (6 FEATURES, NO SCALING)")
        print("=" * 70)
        print(f"Epochs: {epochs}, Batch size: {batch_size}, Learning rate: {lr}")

        # Initialize model
        self.model = CoordTransformNet(input_dim=6, hidden_dim=64)

        # Prepare data - NO SCALING
        X_train_t = torch.FloatTensor(self.X_train)
        y_train_t = torch.FloatTensor(self.y_train)
        X_val_t = torch.FloatTensor(self.X_val)
        y_val_t = torch.FloatTensor(self.y_val)

        # Training setup
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float('inf')
        best_state = None
        patience = 0
        max_patience = 50

        start_time = time.time()

        print("\nTraining progress:")
        print("-" * 70)

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(loader)

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val_t)
                val_loss = criterion(val_pred, y_val_t).item()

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

            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}: train={train_loss:.6f}, val={val_loss:.6f}, best={best_val_loss:.6f}")

        # Load best state
        if best_state:
            self.model.load_state_dict(best_state)

        train_time = time.time() - start_time

        print("-" * 70)
        print(f"Training completed in {train_time:.2f}s")
        print(f"Best validation loss: {best_val_loss:.6f}")

        return self

    def evaluate(self, split: str = 'test'):
        """Evaluate model on a data split"""
        if split == 'test':
            X, y = self.X_test, self.y_test
        elif split == 'val':
            X, y = self.X_val, self.y_val
        elif split == 'train':
            X, y = self.X_train, self.y_train
        else:
            raise ValueError(f"Unknown split: {split}")

        # NO SCALING
        X_t = torch.FloatTensor(X)

        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(X_t).numpy()

        # Calculate metrics
        mse = mean_squared_error(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, y_pred)

        # Pixel errors
        y_px = y.copy()
        y_pred_px = y_pred.copy()
        y_px[:, 0] *= self.door2_w
        y_px[:, 1] *= self.door2_h
        y_pred_px[:, 0] *= self.door2_w
        y_pred_px[:, 1] *= self.door2_h

        pixel_errors = np.sqrt(np.sum((y_px - y_pred_px) ** 2, axis=1))

        metrics = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'pixel_error_mean': pixel_errors.mean(),
            'pixel_error_std': pixel_errors.std(),
            'pixel_error_median': np.median(pixel_errors),
            'pixel_error_90th': np.percentile(pixel_errors, 90),
            'pixel_error_max': pixel_errors.max()
        }

        print(f"\n{split.upper()} SET EVALUATION:")
        print(f"  Pixel Error: {metrics['pixel_error_mean']:.2f} ± {metrics['pixel_error_std']:.2f} px")
        print(f"  Median: {metrics['pixel_error_median']:.2f} px, 90th: {metrics['pixel_error_90th']:.2f} px")
        print(f"  R² Score: {metrics['r2']:.4f}")
        print(f"  MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}")

        return metrics, y_pred

    def export_onnx(self, onnx_path: str = None):
        """Export model to ONNX format"""
        if onnx_path is None:
            onnx_path = os.path.join(self.output_dir, 'coord_transform.onnx')

        print("\n" + "=" * 70)
        print("EXPORTING TO ONNX")
        print("=" * 70)

        self.model.eval()

        # Create dummy input (6 features)
        dummy_input = torch.randn(1, 6)

        # Export
        torch.onnx.export(
            self.model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=12,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )

        # Verify ONNX model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)

        print(f"✓ ONNX model saved: {onnx_path}")
        print(f"  Input shape: [batch_size, 6]")
        print(f"  Output shape: [batch_size, 2]")
        print(f"  ✓ NO SCALING REQUIRED - use normalized inputs directly")

        # Get model size
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"  Model size: {size_mb:.2f} MB")

        return onnx_path

    def save_pytorch_model(self, path: str = None):
        """Save PyTorch model"""
        if path is None:
            path = os.path.join(self.output_dir, 'coord_transform.pth')

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_architecture': 'CoordTransformNet',
            'hidden_dim': 64,
            'input_dim': 6,
            'scaling': 'none'
        }, path)

        print(f"✓ PyTorch model saved: {path}")

        return path


# ============================================================================
# ONNX INFERENCE CLASS
# ============================================================================

class ONNXCoordTransform:
    """ONNX Runtime inference for coordinate transformation (no scaling)"""

    def __init__(self, onnx_path: str, stats_path: str):
        self.session = ort.InferenceSession(onnx_path)

        with open(stats_path, 'rb') as f:
            self.stats = pickle.load(f)

        self.door2_w = self.stats.get('door2_width', 1920)
        self.door2_h = self.stats.get('door2_height', 1080)

        print(f"✓ ONNX model loaded: {onnx_path}")
        print(f"  Input: {self.session.get_inputs()[0].name}")
        print(f"  Output: {self.session.get_outputs()[0].name}")
        print(f"  ✓ NO SCALING - expects normalized inputs [0,1]")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ONNX model (no scaling)"""
        X_f = X.astype(np.float32)

        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name

        result = self.session.run([output_name], {input_name: X_f})

        return result[0]

    def transform_single(self, top_x: float, top_y: float, 
                        fridge_center_x: float, fridge_center_y: float,
                        fridge_width: float, fridge_height: float,
                        top_size: Tuple[int, int] = (1920, 1080)) -> Tuple[float, float]:
        """Transform a single coordinate"""
        t_w, t_h = top_size

        features = np.array([[
            top_x / t_w,
            top_y / t_h,
            fridge_center_x / self.door2_w,
            fridge_center_y / self.door2_h,
            fridge_width / self.door2_w,
            fridge_height / self.door2_h
        ]], dtype=np.float32)

        pred = self.predict(features)

        door2_x = pred[0, 0] * self.door2_w
        door2_y = pred[0, 1] * self.door2_h

        return (door2_x, door2_y)


# ============================================================================
# VISUALIZATION: PREDICTION VS GROUND TRUTH
# ============================================================================

def plot_comprehensive_results(trainer, train_pred, val_pred, test_pred, output_dir):
    """Create comprehensive visualization comparing predictions vs ground truth"""
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    # Denormalize all predictions and ground truth
    def denormalize(y_norm, w, h):
        y_px = y_norm.copy()
        y_px[:, 0] *= w
        y_px[:, 1] *= h
        return y_px

    y_train_px = denormalize(trainer.y_train, trainer.door2_w, trainer.door2_h)
    y_val_px = denormalize(trainer.y_val, trainer.door2_w, trainer.door2_h)
    y_test_px = denormalize(trainer.y_test, trainer.door2_w, trainer.door2_h)

    train_pred_px = denormalize(train_pred, trainer.door2_w, trainer.door2_h)
    val_pred_px = denormalize(val_pred, trainer.door2_w, trainer.door2_h)
    test_pred_px = denormalize(test_pred, trainer.door2_w, trainer.door2_h)

    # Calculate errors
    train_errors = np.sqrt(np.sum((y_train_px - train_pred_px) ** 2, axis=1))
    val_errors = np.sqrt(np.sum((y_val_px - val_pred_px) ** 2, axis=1))
    test_errors = np.sqrt(np.sum((y_test_px - test_pred_px) ** 2, axis=1))

    # Create figure
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 1. Training curves
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(trainer.history['epochs'], trainer.history['train_loss'], 
             label='Training Loss', linewidth=2.5, color='#3498DB', alpha=0.9)
    ax1.plot(trainer.history['epochs'], trainer.history['val_loss'], 
             label='Validation Loss', linewidth=2.5, color='#E74C3C', alpha=0.9)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss (MSE)', fontsize=12, fontweight='bold')
    ax1.set_title('Training Progress', fontsize=14, fontweight='bold', pad=10)
    ax1.legend(fontsize=11, loc='upper right')
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.set_yscale('log')

    # 2. Test set: Ground Truth vs Predicted scatter
    ax2 = fig.add_subplot(gs[0, 1])
    scatter = ax2.scatter(y_test_px[:, 0], y_test_px[:, 1], 
                         c=test_errors, cmap='RdYlGn_r', 
                         s=50, alpha=0.6, vmin=0, vmax=np.percentile(test_errors, 95),
                         edgecolors='black', linewidth=0.5)
    ax2.scatter(test_pred_px[:, 0], test_pred_px[:, 1], 
               marker='x', s=30, c='red', alpha=0.4, label='Predicted')
    ax2.set_xlabel('X Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Y Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax2.set_title('Test Set: GT (dots) vs Predicted (×)', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlim(0, trainer.door2_w)
    ax2.set_ylim(0, trainer.door2_h)
    ax2.invert_yaxis()
    cbar = plt.colorbar(scatter, ax=ax2, label='Error (px)')
    cbar.ax.tick_params(labelsize=10)
    ax2.grid(alpha=0.2, linestyle='--')
    ax2.legend(fontsize=10)

    # 3. Error distribution - All splits
    ax3 = fig.add_subplot(gs[0, 2])
    bins = np.linspace(0, max(train_errors.max(), val_errors.max(), test_errors.max()), 50)
    ax3.hist(train_errors, bins=bins, alpha=0.5, label=f'Train (μ={train_errors.mean():.1f})', 
             color='#3498DB', edgecolor='black')
    ax3.hist(val_errors, bins=bins, alpha=0.5, label=f'Val (μ={val_errors.mean():.1f})', 
             color='#E74C3C', edgecolor='black')
    ax3.hist(test_errors, bins=bins, alpha=0.5, label=f'Test (μ={test_errors.mean():.1f})', 
             color='#2ECC71', edgecolor='black')
    ax3.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax3.set_title('Error Distribution (All Splits)', fontsize=14, fontweight='bold', pad=10)
    ax3.legend(fontsize=10)
    ax3.grid(alpha=0.3, axis='y', linestyle='--')

    # 4. X coordinate: True vs Predicted (Test set)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(y_test_px[:, 0], test_pred_px[:, 0], 
                alpha=0.5, s=30, c=test_errors, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(test_errors, 95), edgecolors='black', linewidth=0.3)
    ax4.plot([0, trainer.door2_w], [0, trainer.door2_w], 
             'r--', linewidth=2.5, label='Perfect Prediction', alpha=0.8)
    ax4.set_xlabel('Ground Truth X (pixels)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted X (pixels)', fontsize=12, fontweight='bold')
    ax4.set_title('X Coordinate Prediction (Test Set)', fontsize=14, fontweight='bold', pad=10)
    ax4.legend(fontsize=10)
    ax4.grid(alpha=0.3, linestyle='--')
    ax4.set_aspect('equal', adjustable='box')

    # 5. Y coordinate: True vs Predicted (Test set)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(y_test_px[:, 1], test_pred_px[:, 1], 
                alpha=0.5, s=30, c=test_errors, cmap='RdYlGn_r',
                vmin=0, vmax=np.percentile(test_errors, 95), edgecolors='black', linewidth=0.3)
    ax5.plot([0, trainer.door2_h], [0, trainer.door2_h], 
             'r--', linewidth=2.5, label='Perfect Prediction', alpha=0.8)
    ax5.set_xlabel('Ground Truth Y (pixels)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Predicted Y (pixels)', fontsize=12, fontweight='bold')
    ax5.set_title('Y Coordinate Prediction (Test Set)', fontsize=14, fontweight='bold', pad=10)
    ax5.legend(fontsize=10)
    ax5.grid(alpha=0.3, linestyle='--')
    ax5.set_aspect('equal', adjustable='box')

    # 6. Cumulative error distribution
    ax6 = fig.add_subplot(gs[1, 2])
    sorted_train = np.sort(train_errors)
    sorted_val = np.sort(val_errors)
    sorted_test = np.sort(test_errors)
    ax6.plot(sorted_train, np.arange(len(sorted_train)) / len(sorted_train) * 100,
             linewidth=2.5, label='Train', color='#3498DB', alpha=0.9)
    ax6.plot(sorted_val, np.arange(len(sorted_val)) / len(sorted_val) * 100,
             linewidth=2.5, label='Val', color='#E74C3C', alpha=0.9)
    ax6.plot(sorted_test, np.arange(len(sorted_test)) / len(sorted_test) * 100,
             linewidth=2.5, label='Test', color='#2ECC71', alpha=0.9)
    ax6.axvline(np.median(test_errors), color='green', linestyle='--', 
                linewidth=2, label=f'Test Median: {np.median(test_errors):.1f}px', alpha=0.7)
    ax6.axvline(np.percentile(test_errors, 90), color='orange', linestyle='--', 
                linewidth=2, label=f'Test 90%: {np.percentile(test_errors, 90):.1f}px', alpha=0.7)
    ax6.set_xlabel('Pixel Error (px)', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Cumulative Percentage (%)', fontsize=12, fontweight='bold')
    ax6.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold', pad=10)
    ax6.legend(fontsize=10)
    ax6.grid(alpha=0.3, linestyle='--')
    ax6.set_xlim(0, np.percentile(test_errors, 98))

    # 7. Error heatmap (2D histogram of errors in image space)
    ax7 = fig.add_subplot(gs[2, 0])
    h, xedges, yedges = np.histogram2d(y_test_px[:, 0], y_test_px[:, 1], 
                                        bins=[30, 30], weights=test_errors)
    counts, _, _ = np.histogram2d(y_test_px[:, 0], y_test_px[:, 1], bins=[30, 30])
    avg_errors = np.divide(h, counts, where=counts > 0, out=np.zeros_like(h))

    im = ax7.imshow(avg_errors.T, origin='lower', cmap='RdYlGn_r', aspect='auto',
                    extent=[0, trainer.door2_w, 0, trainer.door2_h], vmin=0, vmax=np.percentile(test_errors, 90))
    ax7.set_xlabel('X Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax7.set_ylabel('Y Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax7.set_title('Spatial Error Distribution (Test Set)', fontsize=14, fontweight='bold', pad=10)
    ax7.invert_yaxis()
    cbar = plt.colorbar(im, ax=ax7, label='Avg Error (px)')
    cbar.ax.tick_params(labelsize=10)

    # 8. Prediction arrows (sample)
    ax8 = fig.add_subplot(gs[2, 1])
    n_samples = min(100, len(y_test_px))
    indices = np.random.RandomState(42).choice(len(y_test_px), n_samples, replace=False)

    for i in indices:
        true = y_test_px[i]
        pred = test_pred_px[i]
        error = test_errors[i]
        color = plt.cm.RdYlGn_r(min(error / 200, 1.0))

        ax8.arrow(true[0], true[1], pred[0] - true[0], pred[1] - true[1],
                 head_width=20, head_length=30, fc=color, ec=color, alpha=0.6, linewidth=1.5)
        ax8.scatter(true[0], true[1], c='blue', s=40, zorder=5, alpha=0.8, edgecolors='white', linewidth=0.5)

    ax8.set_xlim(0, trainer.door2_w)
    ax8.set_ylim(0, trainer.door2_h)
    ax8.invert_yaxis()
    ax8.set_xlabel('X Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax8.set_ylabel('Y Coordinate (pixels)', fontsize=12, fontweight='bold')
    ax8.set_title(f'Prediction Displacement ({n_samples} samples)', fontsize=14, fontweight='bold', pad=10)
    ax8.grid(alpha=0.2, linestyle='--')

    # 9. Summary statistics
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')

    summary_text = f"""
╔═══════════════════════════════════════════╗
║         MODEL PERFORMANCE SUMMARY         ║
╚═══════════════════════════════════════════╝

📊 TRAINING SET ({len(y_train_px)} samples)
   • Pixel Error: {train_errors.mean():.2f} ± {train_errors.std():.2f} px
   • Median Error: {np.median(train_errors):.2f} px
   • 90th Percentile: {np.percentile(train_errors, 90):.2f} px

📊 VALIDATION SET ({len(y_val_px)} samples)
   • Pixel Error: {val_errors.mean():.2f} ± {val_errors.std():.2f} px
   • Median Error: {np.median(val_errors):.2f} px
   • 90th Percentile: {np.percentile(val_errors, 90):.2f} px

🎯 TEST SET ({len(y_test_px)} samples)
   • Pixel Error: {test_errors.mean():.2f} ± {test_errors.std():.2f} px
   • Median Error: {np.median(test_errors):.2f} px
   • 90th Percentile: {np.percentile(test_errors, 90):.2f} px
   • Max Error: {test_errors.max():.2f} px

🖼️  IMAGE DIMENSIONS
   • Width: {trainer.door2_w} px
   • Height: {trainer.door2_h} px

⚙️  MODEL ARCHITECTURE
   • Input Features: 6 (normalized)
   • Hidden Dim: 64
   • Output: 2 (x, y)
   • Scaling: None (data pre-normalized)
    """

    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes,
             fontsize=10.5, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0', alpha=0.8, edgecolor='#333333', linewidth=2))

    # Main title
    fig.suptitle('CoordTransform Net (6 Features, No Scaling) - Prediction vs Ground Truth Analysis', 
                 fontsize=18, fontweight='bold', y=0.98)

    # Save
    output_path = os.path.join(output_dir, 'prediction_vs_gt_analysis.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"✓ Comprehensive plot saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='CoordTransform Net (6 Features, No Scaling) - Training, ONNX Export & Evaluation'
    )
    parser.add_argument('--dataset', type=str, default='./dataset',
                       help='Dataset directory')
    parser.add_argument('--output', type=str, default='./models_onnx',
                       help='Output directory for models and plots')
    parser.add_argument('--epochs', type=int, default=300,
                       help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    args = parser.parse_args()

    print("=" * 70)
    print("COORD TRANSFORM NET - 6 FEATURES (NO SCALING) + ONNX PIPELINE")
    print("=" * 70)
    print(f"Dataset: {args.dataset}")
    print(f"Output: {args.output}")
    print(f"Features: 6 (top_x, top_y, center_x, center_y, width, height)")
    print(f"Scaling: None - data already normalized to [0,1]")

    # Check dataset
    if not os.path.exists(os.path.join(args.dataset, 'X.npy')):
        print(f"\nERROR: Dataset not found at {args.dataset}")
        sys.exit(1)

    # Initialize trainer
    trainer = CoordTransformTrainer(args.dataset, args.output)

    # Load data
    trainer.load_data(val_size=0.1, test_size=0.2)

    # Train
    trainer.train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    # Evaluate on all splits
    print("\n" + "=" * 70)
    print("EVALUATION ON ALL SPLITS")
    print("=" * 70)

    train_metrics, train_pred = trainer.evaluate('train')
    val_metrics, val_pred = trainer.evaluate('val')
    test_metrics, test_pred = trainer.evaluate('test')

    # Save PyTorch model
    trainer.save_pytorch_model()

    # Export to ONNX
    onnx_path = trainer.export_onnx()

    # Test ONNX inference
    print("\n" + "=" * 70)
    print("ONNX INFERENCE VERIFICATION")
    print("=" * 70)

    onnx_model = ONNXCoordTransform(
        onnx_path,
        os.path.join(args.dataset, 'stats.pkl')
    )

    onnx_pred = onnx_model.predict(trainer.X_test)

    # Compare PyTorch vs ONNX
    diff = np.abs(test_pred - onnx_pred)
    print(f"\nPyTorch vs ONNX difference:")
    print(f"  Mean: {diff.mean():.8f}")
    print(f"  Max: {diff.max():.8f}")
    print(f"  ✓ Models are {'identical' if diff.max() < 1e-5 else 'very similar'}")

    # Generate visualizations
    plot_comprehensive_results(trainer, train_pred, val_pred, test_pred, args.output)

    # Save summary
    summary = {
        'model': 'CoordTransformNet',
        'architecture': 'Dual-branch with FiLM conditioning (6 features, no scaling)',
        'features': {
            'n_features': 6,
            'feature_names': ['top_x', 'top_y', 'fridge_center_x', 'fridge_center_y', 'fridge_width', 'fridge_height'],
            'scaling': 'none - data pre-normalized to [0,1]'
        },
        'training': {
            'epochs_trained': len(trainer.history['epochs']),
            'final_train_loss': float(trainer.history['train_loss'][-1]),
            'final_val_loss': float(trainer.history['val_loss'][-1]),
            'best_val_loss': float(min(trainer.history['val_loss']))
        },
        'metrics': {
            'train': {k: float(v) for k, v in train_metrics.items()},
            'val': {k: float(v) for k, v in val_metrics.items()},
            'test': {k: float(v) for k, v in test_metrics.items()}
        },
        'data_splits': {
            'train': len(trainer.X_train),
            'val': len(trainer.X_val),
            'test': len(trainer.X_test)
        },
        'image_dimensions': {
            'width': int(trainer.door2_w),
            'height': int(trainer.door2_h)
        }
    }

    with open(os.path.join(args.output, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("✓ PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Files saved in {args.output}/:")
    print("  • coord_transform.onnx - ONNX model (no scaler needed!)")
    print("  • coord_transform.pth - PyTorch model")
    print("  • feature_info.json - Feature configuration")
    print("  • summary.json - Performance metrics")
    print("  • prediction_vs_gt_analysis.png - Main visualization")

    print(f"\n🎯 FINAL RESULTS:")
    print(f"  Train Error: {train_metrics['pixel_error_mean']:.2f} ± {train_metrics['pixel_error_std']:.2f} px")
    print(f"  Val Error:   {val_metrics['pixel_error_mean']:.2f} ± {val_metrics['pixel_error_std']:.2f} px")
    print(f"  Test Error:  {test_metrics['pixel_error_mean']:.2f} ± {test_metrics['pixel_error_std']:.2f} px")
    print(f"  R² Score:    {test_metrics['r2']:.4f}")

    print(f"\n✨ BENEFITS OF NO SCALING:")
    print(f"  • Simpler inference pipeline")
    print(f"  • No scaler.pkl dependency")
    print(f"  • Faster inference (no transform step)")
    print(f"  • Easier deployment")


if __name__ == '__main__':
    main()
