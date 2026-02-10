#!/usr/bin/env python3
"""
=============================================================================
COORDINATE TRANSFORMATION MODEL COMPARISON
=============================================================================
Compares Classical CV, ML, and Neural Network approaches for transforming
coordinates from top-view to door2-view using fridge bbox as reference.

Problem: Transform (top_x, top_y) -> (door2_x, door2_y) with varying camera angles
Solution: Use fridge bbox as anchor to condition the transformation

Models:
  - Classical CV: Homography, Affine, Polynomial, Perspective
  - Classical ML: Linear, Ridge, Random Forest, Gradient Boosting, SVR, KNN
  - Neural Networks: MLP, Tiny ResNet, Attention Network

Usage:
  python coordinate_transform_models.py --dataset ./dataset --output ./trained_models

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
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
import time

warnings.filterwarnings('ignore')

# ============================================================================
# DEPENDENCIES CHECK
# ============================================================================

def check_dependencies():
    """Check and report available dependencies"""
    deps = {}
    
    # Core ML
    try:
        import sklearn
        deps['sklearn'] = sklearn.__version__
    except ImportError:
        deps['sklearn'] = None
        print("ERROR: scikit-learn required. Install: pip install scikit-learn")
        sys.exit(1)
    
    # PyTorch
    try:
        import torch
        deps['torch'] = torch.__version__
    except ImportError:
        deps['torch'] = None
        print("WARNING: PyTorch not available - neural network models will be skipped")
    
    # OpenCV
    try:
        import cv2
        deps['cv2'] = cv2.__version__
    except ImportError:
        deps['cv2'] = None
        print("WARNING: OpenCV not available - some CV models will use alternatives")
    
    # Plotting
    try:
        import matplotlib
        deps['matplotlib'] = matplotlib.__version__
    except ImportError:
        deps['matplotlib'] = None
        print("WARNING: matplotlib not available - visualization will be skipped")
    
    return deps

DEPS = check_dependencies()

# ============================================================================
# IMPORTS
# ============================================================================

import joblib
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans

if DEPS['torch']:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

if DEPS['cv2']:
    import cv2

if DEPS['matplotlib']:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ModelResult:
    """Store evaluation results for a model"""
    name: str
    category: str  # 'cv', 'ml', 'nn'
    mse: float
    mae: float
    rmse: float
    r2: float
    pixel_error_mean: float
    pixel_error_std: float
    pixel_error_median: float
    pixel_error_90th: float
    train_time: float
    model: Any = None
    
    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'category': self.category,
            'mse': float(self.mse),
            'mae': float(self.mae),
            'rmse': float(self.rmse),
            'r2': float(self.r2),
            'pixel_error_mean': float(self.pixel_error_mean),
            'pixel_error_std': float(self.pixel_error_std),
            'pixel_error_median': float(self.pixel_error_median),
            'pixel_error_90th': float(self.pixel_error_90th),
            'train_time': float(self.train_time)
        }


# ============================================================================
# NEURAL NETWORK ARCHITECTURES (PyTorch)
# ============================================================================

if DEPS['torch']:
    
    class SimpleMLP(nn.Module):
        """Simple Multi-Layer Perceptron"""
        def __init__(self, input_dim: int = 10, hidden_dims: List[int] = [64, 32, 16]):
            super().__init__()
            layers = []
            prev_dim = input_dim
            for dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                ])
                prev_dim = dim
            layers.append(nn.Linear(prev_dim, 2))
            self.net = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.net(x)
    
    
    class ResidualBlock(nn.Module):
        """Residual block with skip connection"""
        def __init__(self, dim: int):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim)
            )
            self.activation = nn.GELU()
        
        def forward(self, x):
            return self.activation(x + self.block(x))
    
    
    class TinyResNet(nn.Module):
        """ResNet-style network with residual connections"""
        def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_blocks: int = 3):
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU()
            )
            self.res_blocks = nn.Sequential(
                *[ResidualBlock(hidden_dim) for _ in range(num_blocks)]
            )
            self.output = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 2)
            )
        
        def forward(self, x):
            x = self.input_proj(x)
            x = self.res_blocks(x)
            return self.output(x)
    
    
    class AttentionCoordNet(nn.Module):
        """
        Attention-based network that learns to weight bbox features
        based on the input coordinates
        """
        def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_heads: int = 4):
            super().__init__()
            
            # Separate embeddings for position and bbox
            self.pos_embed = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU()
            )
            self.bbox_embed = nn.Sequential(
                nn.Linear(8, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU()
            )
            
            # Cross-attention
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=True
            )
            
            # Output layers
            self.output = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, 2)
            )
        
        def forward(self, x):
            # Split features
            pos = x[:, :2]      # top_x, top_y
            bbox = x[:, 2:]     # bbox features
            
            # Embed
            pos_emb = self.pos_embed(pos).unsqueeze(1)    # (B, 1, D)
            bbox_emb = self.bbox_embed(bbox).unsqueeze(1)  # (B, 1, D)
            
            # Cross-attention: position attends to bbox
            attn_out, _ = self.cross_attn(pos_emb, bbox_emb, bbox_emb)
            
            # Combine and output
            combined = torch.cat([pos_emb.squeeze(1), attn_out.squeeze(1)], dim=-1)
            return self.output(combined)
    
    
    class CoordTransformNet(nn.Module):
        """
        Specialized network for coordinate transformation
        Uses separate branches for position and context (bbox)
        """
        def __init__(self, input_dim: int = 10, hidden_dim: int = 64):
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
            
            # Context branch (bbox features)
            self.ctx_branch = nn.Sequential(
                nn.Linear(8, hidden_dim // 2),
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
            pos = x[:, :2]
            bbox = x[:, 2:]
            
            pos_feat = self.pos_branch(pos)
            ctx_feat = self.ctx_branch(bbox)
            
            # FiLM conditioning: modulate position features with context
            scale = self.scale_net(ctx_feat)
            shift = self.shift_net(ctx_feat)
            
            modulated = pos_feat * (1 + scale) + shift
            
            return self.output(modulated)


# ============================================================================
# MAIN TRAINER CLASS
# ============================================================================

class CoordinateTransformTrainer:
    """
    Main class for training and comparing coordinate transformation models
    """
    
    def __init__(self, dataset_dir: str = './dataset', output_dir: str = './trained_models'):
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        
        # Data
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.stats = None
        
        # Scalers
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        # Results
        self.results: List[ModelResult] = []
        self.models: Dict[str, Any] = {}
        
        # Image dimensions for pixel error calculation
        self.door2_w = 1920
        self.door2_h = 1080
    
    def load_data(self, test_size: float = 0.2, random_state: int = 42):
        """Load and split dataset"""
        print("\n" + "=" * 70)
        print("LOADING DATASET")
        print("=" * 70)
        
        # Load arrays
        self.X = np.load(os.path.join(self.dataset_dir, 'X.npy'))
        self.y = np.load(os.path.join(self.dataset_dir, 'y.npy'))
        
        # Load stats
        with open(os.path.join(self.dataset_dir, 'stats.pkl'), 'rb') as f:
            self.stats = pickle.load(f)
        
        self.door2_w = self.stats.get('door2_width', 1920)
        self.door2_h = self.stats.get('door2_height', 1080)
        
        print(f"Dataset: {self.X.shape[0]} samples, {self.X.shape[1]} features")
        print(f"Image dimensions: door2={self.door2_w}x{self.door2_h}")
        print(f"\nFeatures: [top_x, top_y, fridge_x1, fridge_y1, fridge_x2, fridge_y2,")
        print(f"           fridge_width, fridge_height, fridge_center_x, fridge_center_y]")
        print(f"Target: [door2_x, door2_y] (normalized)")
        
        # Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain: {len(self.X_train)} samples")
        print(f"Test:  {len(self.X_test)} samples")
        
        # Fit scalers
        self.scaler_X.fit(self.X_train)
        self.scaler_y.fit(self.y_train)
        
        # Data statistics
        print(f"\nInput ranges:")
        print(f"  min: {self.X.min(axis=0)[:4]}...")
        print(f"  max: {self.X.max(axis=0)[:4]}...")
        print(f"Output ranges:")
        print(f"  min: {self.y.min(axis=0)}")
        print(f"  max: {self.y.max(axis=0)}")
        
        return self
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Calculate all evaluation metrics"""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Pixel errors (denormalize)
        y_true_px = y_true.copy()
        y_pred_px = y_pred.copy()
        y_true_px[:, 0] *= self.door2_w
        y_true_px[:, 1] *= self.door2_h
        y_pred_px[:, 0] *= self.door2_w
        y_pred_px[:, 1] *= self.door2_h
        
        pixel_errors = np.sqrt(np.sum((y_true_px - y_pred_px) ** 2, axis=1))
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'pixel_error_mean': pixel_errors.mean(),
            'pixel_error_std': pixel_errors.std(),
            'pixel_error_median': np.median(pixel_errors),
            'pixel_error_90th': np.percentile(pixel_errors, 90)
        }
    
    def _evaluate_model(self, name: str, category: str, y_pred: np.ndarray, 
                       model: Any, train_time: float) -> ModelResult:
        """Evaluate model and store result"""
        metrics = self._calculate_metrics(self.y_test, y_pred)
        
        result = ModelResult(
            name=name,
            category=category,
            model=model,
            train_time=train_time,
            **metrics
        )
        
        self.results.append(result)
        self.models[name] = model
        
        print(f"  Pixel Error: {metrics['pixel_error_mean']:.2f} ± {metrics['pixel_error_std']:.2f} px")
        print(f"  R² Score: {metrics['r2']:.4f}, MSE: {metrics['mse']:.6f}")
        
        return result
    
    # ========================================================================
    # CLASSICAL CV MODELS
    # ========================================================================
    
    def train_affine_basic(self) -> ModelResult:
        """Basic affine transformation using only position"""
        print("\n" + "-" * 50)
        print("[CV] Affine Transform (Basic)")
        print("-" * 50)
        
        start = time.time()
        
        # Use only top_x, top_y + homogeneous coord
        X_train_h = np.hstack([self.X_train[:, :2], np.ones((len(self.X_train), 1))])
        X_test_h = np.hstack([self.X_test[:, :2], np.ones((len(self.X_test), 1))])
        
        # Least squares solution
        A, _, _, _ = np.linalg.lstsq(X_train_h, self.y_train, rcond=None)
        y_pred = X_test_h @ A
        
        train_time = time.time() - start
        model = {'type': 'affine_basic', 'A': A}
        
        return self._evaluate_model("Affine (Basic)", "cv", y_pred, model, train_time)
    
    def train_affine_with_bbox(self) -> ModelResult:
        """Affine transformation with bbox center"""
        print("\n" + "-" * 50)
        print("[CV] Affine Transform + BBox Center")
        print("-" * 50)
        
        start = time.time()
        
        # Features: top_x, top_y, fridge_center_x, fridge_center_y, 1
        X_train_ext = np.column_stack([
            self.X_train[:, 0],  # top_x
            self.X_train[:, 1],  # top_y
            self.X_train[:, 8],  # fridge_center_x
            self.X_train[:, 9],  # fridge_center_y
            np.ones(len(self.X_train))
        ])
        
        X_test_ext = np.column_stack([
            self.X_test[:, 0],
            self.X_test[:, 1],
            self.X_test[:, 8],
            self.X_test[:, 9],
            np.ones(len(self.X_test))
        ])
        
        A, _, _, _ = np.linalg.lstsq(X_train_ext, self.y_train, rcond=None)
        y_pred = X_test_ext @ A
        
        train_time = time.time() - start
        model = {'type': 'affine_bbox', 'A': A, 'feature_indices': [0, 1, 8, 9]}
        
        return self._evaluate_model("Affine + BBox", "cv", y_pred, model, train_time)
    
    def train_polynomial(self, degree: int = 2) -> ModelResult:
        """Polynomial transformation"""
        print("\n" + "-" * 50)
        print(f"[CV] Polynomial Transform (degree={degree})")
        print("-" * 50)
        
        start = time.time()
        
        poly = PolynomialFeatures(degree=degree, include_bias=True)
        
        # Use position + bbox center
        X_train_sub = self.X_train[:, [0, 1, 8, 9]]
        X_test_sub = self.X_test[:, [0, 1, 8, 9]]
        
        X_train_poly = poly.fit_transform(X_train_sub)
        X_test_poly = poly.transform(X_test_sub)
        
        A, _, _, _ = np.linalg.lstsq(X_train_poly, self.y_train, rcond=None)
        y_pred = X_test_poly @ A
        
        train_time = time.time() - start
        model = {'type': 'polynomial', 'poly': poly, 'A': A, 'degree': degree}
        
        return self._evaluate_model(f"Polynomial (deg={degree})", "cv", y_pred, model, train_time)
    
    def train_homography_opencv(self) -> Optional[ModelResult]:
        """Estimate homography using OpenCV"""
        if not DEPS['cv2']:
            print("\n[CV] Homography (OpenCV) - SKIPPED (OpenCV not available)")
            return None
        
        print("\n" + "-" * 50)
        print("[CV] Homography (OpenCV)")
        print("-" * 50)
        
        start = time.time()
        
        # Denormalize for OpenCV
        src_pts = self.X_train[:, :2].copy()
        src_pts[:, 0] *= self.stats.get('top_width', 1920)
        src_pts[:, 1] *= self.stats.get('top_height', 1080)
        
        dst_pts = self.y_train.copy()
        dst_pts[:, 0] *= self.door2_w
        dst_pts[:, 1] *= self.door2_h
        
        # Estimate homography with RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if H is None:
            print("  Failed to estimate homography!")
            return None
        
        # Predict on test set
        src_test = self.X_test[:, :2].copy()
        src_test[:, 0] *= self.stats.get('top_width', 1920)
        src_test[:, 1] *= self.stats.get('top_height', 1080)
        
        # Apply homography
        src_test_h = np.hstack([src_test, np.ones((len(src_test), 1))])
        dst_pred_h = (H @ src_test_h.T).T
        dst_pred = dst_pred_h[:, :2] / dst_pred_h[:, 2:3]  # Normalize
        
        # Re-normalize to [0, 1]
        y_pred = dst_pred.copy()
        y_pred[:, 0] /= self.door2_w
        y_pred[:, 1] /= self.door2_h
        
        train_time = time.time() - start
        model = {'type': 'homography', 'H': H}
        
        return self._evaluate_model("Homography (OpenCV)", "cv", y_pred, model, train_time)
    
    def train_adaptive_local_transform(self, n_clusters: int = 5) -> ModelResult:
        """
        Adaptive transformation: cluster by bbox position, fit local transforms
        This handles varying camera angles by grouping similar viewpoints
        """
        print("\n" + "-" * 50)
        print(f"[CV] Adaptive Local Transform (k={n_clusters})")
        print("-" * 50)
        
        start = time.time()
        
        # Cluster by bbox features
        bbox_features = self.X_train[:, 2:10]
        n_clusters = min(n_clusters, len(self.X_train) // 10)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        train_clusters = kmeans.fit_predict(bbox_features)
        
        # Fit local polynomial transforms for each cluster
        cluster_models = {}
        for c in range(n_clusters):
            mask = train_clusters == c
            if mask.sum() < 5:
                continue
            
            X_c = self.X_train[mask, :2]
            y_c = self.y_train[mask]
            
            poly = PolynomialFeatures(degree=2)
            X_poly = poly.fit_transform(X_c)
            A, _, _, _ = np.linalg.lstsq(X_poly, y_c, rcond=None)
            cluster_models[c] = {'poly': poly, 'A': A, 'n_samples': mask.sum()}
        
        # Predict on test set
        test_bbox = self.X_test[:, 2:10]
        test_clusters = kmeans.predict(test_bbox)
        
        y_pred = np.zeros_like(self.y_test)
        for i, c in enumerate(test_clusters):
            if c in cluster_models:
                model = cluster_models[c]
                X_poly = model['poly'].transform(self.X_test[i:i+1, :2])
                y_pred[i] = (X_poly @ model['A']).flatten()
            else:
                # Fallback: use nearest cluster with model
                y_pred[i] = self.y_train.mean(axis=0)
        
        train_time = time.time() - start
        full_model = {
            'type': 'adaptive_local',
            'kmeans': kmeans,
            'cluster_models': cluster_models,
            'n_clusters': n_clusters
        }
        
        return self._evaluate_model(f"Adaptive Local (k={n_clusters})", "cv", y_pred, full_model, train_time)
    
    def train_piecewise_affine(self) -> ModelResult:
        """
        Piecewise affine: divide input space into regions, fit affine per region
        """
        print("\n" + "-" * 50)
        print("[CV] Piecewise Affine Transform")
        print("-" * 50)
        
        start = time.time()
        
        # Divide input space by position quadrants and bbox size
        def get_region(x):
            pos_x = 0 if x[0] < 0.5 else 1
            pos_y = 0 if x[1] < 0.5 else 1
            bbox_size = 0 if x[6] * x[7] < 0.1 else 1  # width * height
            return pos_x + pos_y * 2 + bbox_size * 4
        
        # Group training data by region
        region_data = defaultdict(lambda: {'X': [], 'y': []})
        for x, y in zip(self.X_train, self.y_train):
            r = get_region(x)
            region_data[r]['X'].append(x)
            region_data[r]['y'].append(y)
        
        # Fit affine transform per region
        region_models = {}
        for r, data in region_data.items():
            if len(data['X']) < 3:
                continue
            X_r = np.array(data['X'])
            y_r = np.array(data['y'])
            
            # Use full features + bias
            X_h = np.hstack([X_r, np.ones((len(X_r), 1))])
            A, _, _, _ = np.linalg.lstsq(X_h, y_r, rcond=None)
            region_models[r] = A
        
        # Global fallback model
        X_h_all = np.hstack([self.X_train, np.ones((len(self.X_train), 1))])
        A_global, _, _, _ = np.linalg.lstsq(X_h_all, self.y_train, rcond=None)
        
        # Predict
        y_pred = np.zeros_like(self.y_test)
        for i, x in enumerate(self.X_test):
            r = get_region(x)
            x_h = np.hstack([x, 1])
            if r in region_models:
                y_pred[i] = x_h @ region_models[r]
            else:
                y_pred[i] = x_h @ A_global
        
        train_time = time.time() - start
        model = {
            'type': 'piecewise_affine',
            'region_models': region_models,
            'global_model': A_global,
            'get_region': get_region
        }
        
        return self._evaluate_model("Piecewise Affine", "cv", y_pred, model, train_time)
    
    # ========================================================================
    # CLASSICAL ML MODELS
    # ========================================================================
    
    def train_linear_regression(self) -> ModelResult:
        """Simple linear regression"""
        print("\n" + "-" * 50)
        print("[ML] Linear Regression")
        print("-" * 50)
        
        start = time.time()
        model = LinearRegression()
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        train_time = time.time() - start
        
        return self._evaluate_model("Linear Regression", "ml", y_pred, model, train_time)
    
    def train_ridge(self, alpha: float = 1.0) -> ModelResult:
        """Ridge regression"""
        print("\n" + "-" * 50)
        print(f"[ML] Ridge Regression (α={alpha})")
        print("-" * 50)
        
        start = time.time()
        model = Ridge(alpha=alpha)
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        train_time = time.time() - start
        
        return self._evaluate_model("Ridge Regression", "ml", y_pred, model, train_time)
    
    def train_elastic_net(self, alpha: float = 0.1, l1_ratio: float = 0.5) -> ModelResult:
        """Elastic Net regression"""
        print("\n" + "-" * 50)
        print(f"[ML] Elastic Net (α={alpha}, l1={l1_ratio})")
        print("-" * 50)
        
        start = time.time()
        model = MultiOutputRegressor(ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=1000))
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        train_time = time.time() - start
        
        return self._evaluate_model("Elastic Net", "ml", y_pred, model, train_time)
    
    def train_random_forest(self, n_estimators: int = 100) -> ModelResult:
        """Random Forest regressor"""
        print("\n" + "-" * 50)
        print(f"[ML] Random Forest (n={n_estimators})")
        print("-" * 50)
        
        start = time.time()
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        train_time = time.time() - start
        
        # Feature importance
        importance = model.feature_importances_
        names = ['top_x', 'top_y', 'f_x1', 'f_y1', 'f_x2', 'f_y2', 'f_w', 'f_h', 'f_cx', 'f_cy']
        print("  Top features:", end=" ")
        for n, v in sorted(zip(names, importance), key=lambda x: -x[1])[:3]:
            print(f"{n}={v:.3f}", end=" ")
        print()
        
        return self._evaluate_model("Random Forest", "ml", y_pred, model, train_time)
    
    def train_gradient_boosting(self, n_estimators: int = 100) -> ModelResult:
        """Gradient Boosting regressor"""
        print("\n" + "-" * 50)
        print(f"[ML] Gradient Boosting (n={n_estimators})")
        print("-" * 50)
        
        start = time.time()
        base = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=5,
            random_state=42
        )
        model = MultiOutputRegressor(base)
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        train_time = time.time() - start
        
        return self._evaluate_model("Gradient Boosting", "ml", y_pred, model, train_time)
    
    def train_svr(self, kernel: str = 'rbf', C: float = 1.0) -> ModelResult:
        """Support Vector Regression"""
        print("\n" + "-" * 50)
        print(f"[ML] SVR (kernel={kernel}, C={C})")
        print("-" * 50)
        
        start = time.time()
        
        # Scale for SVR
        X_train_s = self.scaler_X.transform(self.X_train)
        X_test_s = self.scaler_X.transform(self.X_test)
        
        model = MultiOutputRegressor(SVR(kernel=kernel, C=C, epsilon=0.1))
        model.fit(X_train_s, self.y_train)
        y_pred = model.predict(X_test_s)
        train_time = time.time() - start
        
        wrapper = {'type': 'svr', 'model': model, 'scaler': self.scaler_X}
        return self._evaluate_model("SVR (RBF)", "ml", y_pred, wrapper, train_time)
    
    def train_knn(self, n_neighbors: int = 5) -> ModelResult:
        """K-Nearest Neighbors regressor"""
        print("\n" + "-" * 50)
        print(f"[ML] KNN (k={n_neighbors})")
        print("-" * 50)
        
        start = time.time()
        
        X_train_s = self.scaler_X.transform(self.X_train)
        X_test_s = self.scaler_X.transform(self.X_test)
        
        model = KNeighborsRegressor(n_neighbors=n_neighbors, weights='distance')
        model.fit(X_train_s, self.y_train)
        y_pred = model.predict(X_test_s)
        train_time = time.time() - start
        
        wrapper = {'type': 'knn', 'model': model, 'scaler': self.scaler_X}
        return self._evaluate_model(f"KNN (k={n_neighbors})", "ml", y_pred, wrapper, train_time)
    
    def train_mlp_sklearn(self) -> ModelResult:
        """MLP using sklearn"""
        print("\n" + "-" * 50)
        print("[ML] MLP (sklearn)")
        print("-" * 50)
        
        start = time.time()
        
        X_train_s = self.scaler_X.transform(self.X_train)
        X_test_s = self.scaler_X.transform(self.X_test)
        
        model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False
        )
        model.fit(X_train_s, self.y_train)
        y_pred = model.predict(X_test_s)
        train_time = time.time() - start
        
        wrapper = {'type': 'mlp_sklearn', 'model': model, 'scaler': self.scaler_X}
        return self._evaluate_model("MLP (sklearn)", "ml", y_pred, wrapper, train_time)
    
    # ========================================================================
    # NEURAL NETWORK MODELS (PyTorch)
    # ========================================================================
    
    def _train_pytorch_model(self, model: nn.Module, name: str, 
                             epochs: int = 200, lr: float = 0.001,
                             batch_size: int = 32) -> ModelResult:
        """Generic PyTorch training loop"""
        
        X_train_s = self.scaler_X.transform(self.X_train)
        X_test_s = self.scaler_X.transform(self.X_test)
        
        X_train_t = torch.FloatTensor(X_train_s)
        y_train_t = torch.FloatTensor(self.y_train)
        X_test_t = torch.FloatTensor(X_test_s)
        
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        best_loss = float('inf')
        best_state = None
        patience = 0
        
        start = time.time()
        
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            
            scheduler.step()
            avg_loss = epoch_loss / len(loader)
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            
            if patience >= 30:
                print(f"  Early stop at epoch {epoch}")
                break
            
            if (epoch + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}: loss={avg_loss:.6f}")
        
        # Load best state
        if best_state:
            model.load_state_dict(best_state)
        
        train_time = time.time() - start
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_t).numpy()
        
        wrapper = {
            'type': 'pytorch',
            'model': model,
            'model_state': model.state_dict(),
            'scaler': self.scaler_X
        }
        
        return self._evaluate_model(name, "nn", y_pred, wrapper, train_time)
    
    def train_mlp_pytorch(self, epochs: int = 200) -> Optional[ModelResult]:
        """Simple MLP using PyTorch"""
        if not DEPS['torch']:
            print("\n[NN] MLP (PyTorch) - SKIPPED (PyTorch not available)")
            return None
        
        print("\n" + "-" * 50)
        print(f"[NN] MLP (PyTorch, epochs={epochs})")
        print("-" * 50)
        
        model = SimpleMLP(input_dim=10, hidden_dims=[64, 32, 16])
        return self._train_pytorch_model(model, "MLP (PyTorch)", epochs)
    
    def train_resnet_tiny(self, epochs: int = 200) -> Optional[ModelResult]:
        """Tiny ResNet with residual connections"""
        if not DEPS['torch']:
            print("\n[NN] Tiny ResNet - SKIPPED (PyTorch not available)")
            return None
        
        print("\n" + "-" * 50)
        print(f"[NN] Tiny ResNet (epochs={epochs})")
        print("-" * 50)
        
        model = TinyResNet(input_dim=10, hidden_dim=64, num_blocks=3)
        return self._train_pytorch_model(model, "Tiny ResNet", epochs)
    
    def train_attention_net(self, epochs: int = 200) -> Optional[ModelResult]:
        """Attention-based coordinate network"""
        if not DEPS['torch']:
            print("\n[NN] Attention Net - SKIPPED (PyTorch not available)")
            return None
        
        print("\n" + "-" * 50)
        print(f"[NN] Attention Net (epochs={epochs})")
        print("-" * 50)
        
        model = AttentionCoordNet(input_dim=10, hidden_dim=64, num_heads=4)
        return self._train_pytorch_model(model, "Attention Net", epochs)
    
    def train_coord_transform_net(self, epochs: int = 200) -> Optional[ModelResult]:
        """Specialized coordinate transformation network"""
        if not DEPS['torch']:
            print("\n[NN] CoordTransform Net - SKIPPED (PyTorch not available)")
            return None
        
        print("\n" + "-" * 50)
        print(f"[NN] CoordTransform Net (epochs={epochs})")
        print("-" * 50)
        
        model = CoordTransformNet(input_dim=10, hidden_dim=64)
        return self._train_pytorch_model(model, "CoordTransform Net", epochs)
    
    # ========================================================================
    # TRAINING ALL MODELS
    # ========================================================================
    
    def train_all(self, skip_slow: bool = False):
        """Train all models"""
        print("\n" + "=" * 70)
        print("TRAINING ALL MODELS")
        print("=" * 70)
        
        # Classical CV
        print("\n>>> CLASSICAL COMPUTER VISION <<<")
        self.train_affine_basic()
        self.train_affine_with_bbox()
        self.train_polynomial(degree=2)
        self.train_polynomial(degree=3)
        self.train_homography_opencv()
        self.train_adaptive_local_transform(n_clusters=5)
        self.train_piecewise_affine()
        
        # Classical ML
        print("\n>>> CLASSICAL MACHINE LEARNING <<<")
        self.train_linear_regression()
        self.train_ridge()
        self.train_elastic_net()
        self.train_random_forest()
        self.train_gradient_boosting()
        if not skip_slow:
            self.train_svr()
        self.train_knn(n_neighbors=5)
        self.train_knn(n_neighbors=10)
        self.train_mlp_sklearn()
        
        # Neural Networks
        print("\n>>> NEURAL NETWORKS <<<")
        self.train_mlp_pytorch()
        self.train_resnet_tiny()
        self.train_attention_net()
        self.train_coord_transform_net()
        
        return self
    
    # ========================================================================
    # RESULTS AND SAVING
    # ========================================================================
    
    def print_results(self) -> ModelResult:
        """Print comparison table and return best model"""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON (sorted by pixel error)")
        print("=" * 80)
        
        sorted_results = sorted(self.results, key=lambda x: x.pixel_error_mean)
        
        print(f"\n{'Rank':<4} {'Model':<25} {'Category':<6} {'Pixel Error':>18} {'R²':>10} {'Time':>8}")
        print("-" * 80)
        
        for i, r in enumerate(sorted_results):
            err_str = f"{r.pixel_error_mean:.2f}±{r.pixel_error_std:.2f}"
            print(f"{i+1:<4} {r.name:<25} {r.category:<6} {err_str:>18} {r.r2:>10.4f} {r.train_time:>7.2f}s")
        
        best = sorted_results[0]
        
        print("\n" + "=" * 80)
        print(f"🏆 BEST MODEL: {best.name}")
        print("=" * 80)
        print(f"  Category: {best.category.upper()}")
        print(f"  Pixel Error: {best.pixel_error_mean:.2f} ± {best.pixel_error_std:.2f} px")
        print(f"  Median Error: {best.pixel_error_median:.2f} px")
        print(f"  90th Percentile: {best.pixel_error_90th:.2f} px")
        print(f"  R² Score: {best.r2:.4f}")
        print(f"  MSE: {best.mse:.6f}")
        print(f"  Training Time: {best.train_time:.2f}s")
        
        return best
    
    def save_models(self):
        """Save all models and results"""
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Find best
        best = min(self.results, key=lambda x: x.pixel_error_mean)
        
        # Save best model
        print(f"\nSaving models to {self.output_dir}/")
        
        best_path = os.path.join(self.output_dir, 'best_model.pkl')
        joblib.dump(best.model, best_path)
        print(f"  ✓ Best model: {best.name}")
        
        # Save all models
        for name, model in self.models.items():
            safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '').replace(',', '')
            path = os.path.join(self.output_dir, f'{safe_name}.pkl')
            try:
                joblib.dump(model, path)
            except Exception as e:
                print(f"  ✗ Could not save {name}: {e}")
        
        # Save results JSON
        results_data = [r.to_dict() for r in self.results]
        with open(os.path.join(self.output_dir, 'all_results.json'), 'w') as f:
            json.dump(results_data, f, indent=2)
        
        # Save metadata
        metadata = {
            'best_model': best.name,
            'best_pixel_error': best.pixel_error_mean,
            'best_r2': best.r2,
            'total_models': len(self.results),
            'dataset_size': len(self.X),
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'door2_dimensions': [self.door2_w, self.door2_h],
            'stats': {k: v.tolist() if isinstance(v, np.ndarray) else v 
                     for k, v in self.stats.items()}
        }
        with open(os.path.join(self.output_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save scaler
        joblib.dump(self.scaler_X, os.path.join(self.output_dir, 'scaler_X.pkl'))
        
        print(f"  ✓ Results: all_results.json")
        print(f"  ✓ Metadata: metadata.json")
        print(f"  ✓ Scaler: scaler_X.pkl")
    
    def plot_results(self, output_path: str = None):
        """Generate comparison plots"""
        if not DEPS['matplotlib']:
            print("matplotlib not available - skipping plots")
            return
        
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'comparison.png')
        
        sorted_results = sorted(self.results, key=lambda x: x.pixel_error_mean)
        
        names = [r.name for r in sorted_results]
        errors = [r.pixel_error_mean for r in sorted_results]
        stds = [r.pixel_error_std for r in sorted_results]
        r2s = [r.r2 for r in sorted_results]
        categories = [r.category for r in sorted_results]
        
        # Colors by category
        color_map = {'cv': '#E74C3C', 'ml': '#3498DB', 'nn': '#2ECC71'}
        colors = [color_map[c] for c in categories]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Pixel Error
        ax1 = axes[0]
        bars = ax1.barh(range(len(names)), errors, xerr=stds, color=colors, alpha=0.8, capsize=3)
        ax1.set_yticks(range(len(names)))
        ax1.set_yticklabels(names, fontsize=9)
        ax1.set_xlabel('Pixel Error (px)')
        ax1.set_title('Model Comparison: Pixel Error (lower = better)')
        ax1.grid(axis='x', alpha=0.3)
        
        # R² Score
        ax2 = axes[1]
        ax2.barh(range(len(names)), r2s, color=colors, alpha=0.8)
        ax2.set_yticks(range(len(names)))
        ax2.set_yticklabels(names, fontsize=9)
        ax2.set_xlabel('R² Score')
        ax2.set_title('Model Comparison: R² (higher = better)')
        ax2.grid(axis='x', alpha=0.3)
        ax2.set_xlim([min(0, min(r2s) - 0.1), 1.0])
        
        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#E74C3C', alpha=0.8, label='Classical CV'),
            Patch(facecolor='#3498DB', alpha=0.8, label='Classical ML'),
            Patch(facecolor='#2ECC71', alpha=0.8, label='Neural Networks')
        ]
        ax2.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n  ✓ Plot saved: {output_path}")


# ============================================================================
# INFERENCE CLASS
# ============================================================================

class CoordinateTransformInference:
    """Class for using trained models"""
    
    def __init__(self, model_dir: str = './trained_models', dataset_dir: str = './dataset'):
        self.model_dir = model_dir
        self.dataset_dir = dataset_dir
        self.model = None
        self.scaler = None
        self.stats = None
        self.model_name = None
        
        self._load_resources()
    
    def _load_resources(self):
        """Load scaler and stats"""
        # Load scaler
        scaler_path = os.path.join(self.model_dir, 'scaler_X.pkl')
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        
        # Load stats
        stats_path = os.path.join(self.dataset_dir, 'stats.pkl')
        if os.path.exists(stats_path):
            with open(stats_path, 'rb') as f:
                self.stats = pickle.load(f)
    
    def load_model(self, name: str = 'best'):
        """Load a trained model"""
        if name == 'best':
            path = os.path.join(self.model_dir, 'best_model.pkl')
            meta_path = os.path.join(self.model_dir, 'metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                self.model_name = meta.get('best_model', 'best')
        else:
            safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')
            path = os.path.join(self.model_dir, f'{safe_name}.pkl')
            self.model_name = name
        
        self.model = joblib.load(path)
        print(f"Loaded model: {self.model_name}")
        return self
    
    def transform(self, top_x: float, top_y: float, fridge_bbox: Dict[str, float],
                  top_size: Tuple[int, int] = (1920, 1080),
                  door2_size: Tuple[int, int] = None) -> Tuple[float, float]:
        """
        Transform a single point from top view to door2 view
        
        Args:
            top_x, top_y: Top view coordinates in pixels
            fridge_bbox: Dict with x1, y1, x2, y2, width, height, center_x, center_y
            top_size: (width, height) of top view image
            door2_size: (width, height) of door2 view image
        
        Returns:
            (door2_x, door2_y) in pixels
        """
        if self.model is None:
            raise ValueError("No model loaded")
        
        # Get dimensions
        if door2_size is None:
            d_w = self.stats.get('door2_width', 1920)
            d_h = self.stats.get('door2_height', 1080)
        else:
            d_w, d_h = door2_size
        t_w, t_h = top_size
        
        # Build feature vector (normalized)
        features = np.array([[
            top_x / t_w,
            top_y / t_h,
            fridge_bbox['x1'] / d_w,
            fridge_bbox['y1'] / d_h,
            fridge_bbox['x2'] / d_w,
            fridge_bbox['y2'] / d_h,
            fridge_bbox['width'] / d_w,
            fridge_bbox['height'] / d_h,
            fridge_bbox['center_x'] / d_w,
            fridge_bbox['center_y'] / d_h
        ]], dtype=np.float32)
        
        # Predict based on model type
        pred_norm = self._predict(features)
        
        # Denormalize
        door2_x = pred_norm[0, 0] * d_w
        door2_y = pred_norm[0, 1] * d_h
        
        return (door2_x, door2_y)
    
    def _predict(self, features: np.ndarray) -> np.ndarray:
        """Make prediction with the loaded model"""
        model = self.model
        
        # Handle wrapper types
        if isinstance(model, dict):
            model_type = model.get('type', '')
            
            if model_type == 'affine_basic':
                X_h = np.hstack([features[:, :2], np.ones((len(features), 1))])
                return X_h @ model['A']
            
            elif model_type == 'affine_bbox':
                idx = model['feature_indices']
                X_ext = np.column_stack([features[:, i] for i in idx] + [np.ones(len(features))])
                return X_ext @ model['A']
            
            elif model_type == 'polynomial':
                X_sub = features[:, [0, 1, 8, 9]]
                X_poly = model['poly'].transform(X_sub)
                return X_poly @ model['A']
            
            elif model_type in ('svr', 'knn', 'mlp_sklearn'):
                scaler = model.get('scaler', self.scaler)
                features_s = scaler.transform(features) if scaler else features
                return model['model'].predict(features_s)
            
            elif model_type == 'pytorch':
                scaler = model.get('scaler', self.scaler)
                features_s = scaler.transform(features) if scaler else features
                torch_model = model['model']
                torch_model.eval()
                with torch.no_grad():
                    return torch_model(torch.FloatTensor(features_s)).numpy()
            
            elif model_type == 'homography':
                # Denormalize, apply H, renormalize
                t_w = self.stats.get('top_width', 1920)
                t_h = self.stats.get('top_height', 1080)
                d_w = self.stats.get('door2_width', 1920)
                d_h = self.stats.get('door2_height', 1080)
                
                pts = features[:, :2].copy()
                pts[:, 0] *= t_w
                pts[:, 1] *= t_h
                pts_h = np.hstack([pts, np.ones((len(pts), 1))])
                
                H = model['H']
                dst_h = (H @ pts_h.T).T
                dst = dst_h[:, :2] / dst_h[:, 2:3]
                
                result = dst.copy()
                result[:, 0] /= d_w
                result[:, 1] /= d_h
                return result
        
        # Standard sklearn model
        if hasattr(model, 'predict'):
            return model.predict(features)
        
        raise ValueError(f"Unknown model type: {type(model)}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Coordinate Transformation Model Comparison')
    parser.add_argument('--dataset', type=str, default='./dataset', help='Dataset directory')
    parser.add_argument('--output', type=str, default='./trained_models', help='Output directory')
    parser.add_argument('--skip-slow', action='store_true', help='Skip slow models (SVR)')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test split ratio')
    args = parser.parse_args()
    
    print("=" * 70)
    print("COORDINATE TRANSFORMATION - MODEL COMPARISON")
    print("=" * 70)
    print(f"Dataset: {args.dataset}")
    print(f"Output: {args.output}")
    
    # Check dataset exists
    if not os.path.exists(os.path.join(args.dataset, 'X.npy')):
        print(f"\nERROR: Dataset not found at {args.dataset}")
        print("Please run your data preparation script first.")
        sys.exit(1)
    
    # Initialize trainer
    trainer = CoordinateTransformTrainer(
        dataset_dir=args.dataset,
        output_dir=args.output
    )
    
    # Load data
    trainer.load_data(test_size=args.test_size)
    
    # Train all models
    trainer.train_all(skip_slow=args.skip_slow)
    
    # Print results
    best = trainer.print_results()
    
    # Save
    trainer.save_models()
    trainer.plot_results()
    
    print("\n" + "=" * 70)
    print("✓ COMPLETE!")
    print("=" * 70)
    print(f"\nBest model: {best.name}")
    print(f"Pixel error: {best.pixel_error_mean:.2f} ± {best.pixel_error_std:.2f} px")
    print(f"\nTo use for inference:")
    print("  from coordinate_transform_models import CoordinateTransformInference")
    print("  inf = CoordinateTransformInference('./trained_models', './dataset')")
    print("  inf.load_model('best')")
    print("  x, y = inf.transform(top_x, top_y, fridge_bbox)")


if __name__ == '__main__':
    main()