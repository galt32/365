"""
Inference Script for Normalized Coordinate Mapping Model
Use trained model to predict door2 coordinates from top view coordinates
Handles normalized [0, 1] coordinates
"""

import torch
import numpy as np


"""
Model Training Script for Coordinate Mapping (NORMALIZED VERSION)
Works with coordinates normalized to [0, 1] range
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from typing import Dict, Tuple


class CoordinateDataset(Dataset):
    """PyTorch Dataset for normalized coordinate mapping"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, stats: Dict = None, apply_standardization: bool = False):
        """
        Initialize dataset
        
        Args:
            X: Input features (N, 10) - already normalized to [0, 1]
            y: Output coordinates (N, 2) - already normalized to [0, 1]
            stats: Normalization statistics (optional)
            apply_standardization: Whether to apply additional standardization (z-score)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.stats = stats
        
        # Optional: Apply z-score standardization on top of [0,1] normalization
        # This can help with training stability, but is not strictly necessary
        if apply_standardization and stats is not None:
            X_mean = torch.FloatTensor(stats['X_mean'])
            X_std = torch.FloatTensor(stats['X_std'])
            self.X = (self.X - X_mean) / X_std
            
            y_mean = torch.FloatTensor(stats['y_mean'])
            y_std = torch.FloatTensor(stats['y_std'])
            self.y = (self.y - y_mean) / y_std
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CoordinateMappingModel(nn.Module):
    """
    Small MLP for normalized coordinate mapping
    Architecture: Input(10) -> Hidden(128) -> Hidden(64) -> Hidden(32) -> Output(2)
    Output uses sigmoid activation to ensure [0, 1] range
    """
    
    def __init__(self, input_dim: int = 10, hidden_dims: list = [128, 64, 32], output_dim: int = 2):
        """
        Initialize model
        
        Args:
            input_dim: Number of input features (10: top_x, top_y, 8 fridge features)
            hidden_dims: List of hidden layer dimensions
            output_dim: Number of output coordinates (2: door2_x, door2_y)
        """
        super(CoordinateMappingModel, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Hidden layers with ReLU activation and dropout
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim
        
        # Output layer (no activation here, we'll add sigmoid separately)
        self.features = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, output_dim)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize model weights"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, x):
        """Forward pass with sigmoid to constrain outputs to [0, 1]"""
        features = self.features(x)
        output = self.output_layer(features)
        # Apply sigmoid to ensure outputs are in [0, 1] range
        return torch.sigmoid(output)


class Trainer:
    """Model trainer for normalized coordinates"""
    
    def __init__(self, model: nn.Module, device: str = 'mps'):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model
            device: Device to train on ('cpu' or 'cuda')
        """
        self.model = model.to(device)
        self.device = device
        self.history = {
            'train_loss': [],
            'val_loss': []
        }
    
    def train_epoch(self, dataloader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            predictions = self.model(X_batch)
            loss = criterion(predictions, y_batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def validate(self, dataloader: DataLoader, criterion: nn.Module) -> float:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                predictions = self.model(X_batch)
                loss = criterion(predictions, y_batch)
                
                total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, 
            epochs: int = 200, lr: float = 0.001):
        """
        Train model
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            lr: Learning rate
        """
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                          factor=0.5, patience=10)
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 20
        
        print(f"\nTraining on {self.device}...")
        print(f"Epochs: {epochs}, Learning Rate: {lr}")
        print("-" * 60)
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            
            # Validate
            val_loss = self.validate(val_loader, criterion)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        print("-" * 60)
        print(f"Training complete! Best validation loss: {best_val_loss:.6f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model.pth', weights_only=False))
    
    def evaluate(self, dataloader: DataLoader, stats: Dict, apply_standardization: bool = False) -> Dict:
        """
        Evaluate model and compute metrics in pixel coordinates
        
        Args:
            dataloader: Data loader
            stats: Statistics dictionary with image dimensions
            apply_standardization: Whether standardization was applied during training
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                pred = self.model(X_batch)
                predictions.append(pred.cpu())
                targets.append(y_batch)
        
        predictions = torch.cat(predictions, dim=0).numpy()
        targets = torch.cat(targets, dim=0).numpy()
        
        # If standardization was applied during training, denormalize
        if apply_standardization:
            y_mean = stats['y_mean']
            y_std = stats['y_std']
            predictions = predictions * y_std + y_mean
            targets = targets * y_std + y_mean
        
        # Convert normalized [0, 1] coordinates to pixels
        door2_width = stats.get('door2_width', 2880)  # Default if not available
        door2_height = stats.get('door2_height', 1620)
        
        predictions_pixels = predictions * np.array([door2_width, door2_height])
        targets_pixels = targets * np.array([door2_width, door2_height])
        
        # Compute metrics in pixels
        mae = np.abs(predictions_pixels - targets_pixels).mean(axis=0)
        mse = ((predictions_pixels - targets_pixels) ** 2).mean(axis=0)
        rmse = np.sqrt(mse)
        
        # Also compute metrics in normalized space
        mae_norm = np.abs(predictions - targets).mean(axis=0)
        
        metrics = {
            'mae_x_pixels': mae[0],
            'mae_y_pixels': mae[1],
            'mae_overall_pixels': mae.mean(),
            'rmse_x_pixels': rmse[0],
            'rmse_y_pixels': rmse[1],
            'rmse_overall_pixels': rmse.mean(),
            'mae_x_normalized': mae_norm[0],
            'mae_y_normalized': mae_norm[1],
            'mae_overall_normalized': mae_norm.mean()
        }
        
        return metrics
    
    def plot_history(self, save_path: str = 'training_history.png'):
        """Plot training history"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.history['train_loss'], label='Train Loss')
        plt.plot(self.history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Training History - Normalized Coordinates')
        plt.legend()
        plt.grid(True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        plt.close()


def load_dataset(data_dir: str = './dataset') -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load prepared dataset
    
    Args:
        data_dir: Directory containing dataset files
        
    Returns:
        X, y, stats
    """
    X = np.load(os.path.join(data_dir, 'X.npy'))
    y = np.load(os.path.join(data_dir, 'y.npy'))
    
    with open(os.path.join(data_dir, 'stats.pkl'), 'rb') as f:
        stats = pickle.load(f)
    
    return X, y, stats


def main():
    """Main training function"""
    
    # Configuration
    DATA_DIR = './dataset'
    BATCH_SIZE = 32
    EPOCHS = 200
    LEARNING_RATE = 0.001
    VAL_SPLIT = 0.2
    RANDOM_SEED = 42
    APPLY_STANDARDIZATION = False  # Set to True if you want z-score standardization on top of normalization
    
    # Set random seeds
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # Device
    device = 'mps'#'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading dataset from {DATA_DIR}...")
    X, y, stats = load_dataset(DATA_DIR)
    print(f"Loaded {len(X)} samples")
    
    # Check if coordinates are normalized
    if stats.get('coordinates_normalized', False):
        print("✓ Coordinates are normalized to [0, 1] range")
        print(f"  Door2 image dimensions: {stats['door2_width']} x {stats['door2_height']}")
        print(f"  Top image dimensions: {stats['top_width']} x {stats['top_height']}")
    
    # Create dataset
    full_dataset = CoordinateDataset(X, y, stats, apply_standardization=APPLY_STANDARDIZATION)
    
    # Split into train and validation
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Create model
    model = CoordinateMappingModel(
        input_dim=10,  # top_x, top_y, fridge bbox (8 features)
        hidden_dims=[128, 64, 32],  # Slightly larger for 10 inputs
        output_dim=2  # door2_x, door2_y (normalized)
    )
    
    print(f"\nModel Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    trainer = Trainer(model, device=device)
    trainer.fit(train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE)
    
    # Evaluate
    print("\n" + "=" * 60)
    print("Evaluation Metrics:")
    print("=" * 60)
    
    train_metrics = trainer.evaluate(train_loader, stats, APPLY_STANDARDIZATION)
    print("\nTrain Set (in pixels):")
    print(f"  MAE (x-axis): {train_metrics['mae_x_pixels']:.2f} pixels")
    print(f"  MAE (y-axis): {train_metrics['mae_y_pixels']:.2f} pixels")
    print(f"  MAE (overall): {train_metrics['mae_overall_pixels']:.2f} pixels")
    print(f"  RMSE (x-axis): {train_metrics['rmse_x_pixels']:.2f} pixels")
    print(f"  RMSE (y-axis): {train_metrics['rmse_y_pixels']:.2f} pixels")
    print(f"\nTrain Set (normalized [0-1]):")
    print(f"  MAE (x-axis): {train_metrics['mae_x_normalized']:.4f}")
    print(f"  MAE (y-axis): {train_metrics['mae_y_normalized']:.4f}")
    
    val_metrics = trainer.evaluate(val_loader, stats, APPLY_STANDARDIZATION)
    print("\nValidation Set (in pixels):")
    print(f"  MAE (x-axis): {val_metrics['mae_x_pixels']:.2f} pixels")
    print(f"  MAE (y-axis): {val_metrics['mae_y_pixels']:.2f} pixels")
    print(f"  MAE (overall): {val_metrics['mae_overall_pixels']:.2f} pixels")
    print(f"  RMSE (x-axis): {val_metrics['rmse_x_pixels']:.2f} pixels")
    print(f"  RMSE (y-axis): {val_metrics['rmse_y_pixels']:.2f} pixels")
    print(f"\nValidation Set (normalized [0-1]):")
    print(f"  MAE (x-axis): {val_metrics['mae_x_normalized']:.4f}")
    print(f"  MAE (y-axis): {val_metrics['mae_y_normalized']:.4f}")
    
    # Plot training history
    trainer.plot_history('training_history.png')
    
    # Save final model and stats
    torch.save({
        'model_state_dict': model.state_dict(),
        'stats': stats,
        'config': {
            'input_dim': 10,
            'hidden_dims': [128, 64, 32],
            'output_dim': 2,
            'apply_standardization': APPLY_STANDARDIZATION
        }
    }, 'coordinate_mapping_model.pth')
    
    print("\n✓ Model saved to 'coordinate_mapping_model.pth'")
    print("✓ Best model saved to 'best_model.pth'")
    print("\nTraining complete!")


class CoordinateMapper:
    """Wrapper for making predictions with trained model (normalized version)"""
    
    def __init__(self, model_path: str = 'coordinate_mapping_model.pth', device: str = 'mps'):
        """
        Initialize predictor
        
        Args:
            model_path: Path to saved model checkpoint
            device: Device to run inference on
        """
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.stats = checkpoint['stats']
        config = checkpoint['config']
        
        # Check if coordinates are normalized
        self.normalized = self.stats.get('coordinates_normalized', False)
        self.apply_standardization = config.get('apply_standardization', False)
        
        # Get image dimensions
        self.door2_width = self.stats.get('door2_width', 2880)
        self.door2_height = self.stats.get('door2_height', 1620)
        self.top_width = self.stats.get('top_width', 3040)
        self.top_height = self.stats.get('top_height', 1710)
        
        # Create model
        self.model = CoordinateMappingModel(
            input_dim=config['input_dim'],
            hidden_dims=config['hidden_dims'],
            output_dim=config['output_dim']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Running on {device}")
        print(f"Coordinates normalized: {self.normalized}")
        print(f"Image dimensions - Door2: {self.door2_width}x{self.door2_height}, Top: {self.top_width}x{self.top_height}")
    
    def predict_normalized(self, 
                          top_x_norm: float, top_y_norm: float,
                          fridge_x1_norm: float, fridge_y1_norm: float,
                          fridge_x2_norm: float, fridge_y2_norm: float,
                          fridge_width_norm: float, fridge_height_norm: float,
                          fridge_center_x_norm: float, fridge_center_y_norm: float) -> tuple:
        """
        Predict door2 coordinates from normalized inputs
        
        Args:
            All inputs should be normalized to [0, 1] range
            
        Returns:
            (door2_x_norm, door2_y_norm) - normalized coordinates in [0, 1]
        """
        # Prepare input (all normalized)
        X = np.array([[
            top_x_norm, top_y_norm,
            fridge_x1_norm, fridge_y1_norm,
            fridge_x2_norm, fridge_y2_norm,
            fridge_width_norm, fridge_height_norm,
            fridge_center_x_norm, fridge_center_y_norm
        ]], dtype=np.float32)
        
        # Apply standardization if it was used during training
        if self.apply_standardization:
            X_mean = self.stats['X_mean']
            X_std = self.stats['X_std']
            X = (X - X_mean) / X_std
        
        # Predict
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_pred = self.model(X_tensor).cpu().numpy()
        
        # Denormalize if standardization was applied
        if self.apply_standardization:
            y_mean = self.stats['y_mean']
            y_std = self.stats['y_std']
            y_pred = y_pred * y_std + y_mean
        
        return float(y_pred[0, 0]), float(y_pred[0, 1])
    
    def predict(self, 
                top_x: float, top_y: float,
                fridge_x1: float, fridge_y1: float,
                fridge_x2: float, fridge_y2: float,
                fridge_width: float = None, fridge_height: float = None,
                fridge_center_x: float = None, fridge_center_y: float = None,
                top_image_width: int = None, top_image_height: int = None,
                door2_image_width: int = None, door2_image_height: int = None) -> tuple:
        """
        Predict door2 coordinates from pixel coordinates
        
        Args:
            top_x, top_y: Coordinates in top view (pixels)
            fridge_x1, fridge_y1, fridge_x2, fridge_y2: Fridge bbox in door2 view (pixels)
            fridge_width, fridge_height: Fridge size (pixels, optional - calculated if not provided)
            fridge_center_x, fridge_center_y: Fridge center (pixels, optional - calculated if not provided)
            top_image_width, top_image_height: Top image dimensions (uses defaults if not provided)
            door2_image_width, door2_image_height: Door2 image dimensions (uses defaults if not provided)
            
        Returns:
            (door2_x, door2_y) - coordinates in door2 view (pixels)
        """
        # Use provided dimensions or defaults
        top_w = top_image_width if top_image_width is not None else self.top_width
        top_h = top_image_height if top_image_height is not None else self.top_height
        door2_w = door2_image_width if door2_image_width is not None else self.door2_width
        door2_h = door2_image_height if door2_image_height is not None else self.door2_height
        
        # Calculate fridge features if not provided
        if fridge_width is None:
            fridge_width = fridge_x2 - fridge_x1
        if fridge_height is None:
            fridge_height = fridge_y2 - fridge_y1
        if fridge_center_x is None:
            fridge_center_x = (fridge_x1 + fridge_x2) / 2
        if fridge_center_y is None:
            fridge_center_y = (fridge_y1 + fridge_y2) / 2
        
        # Normalize inputs to [0, 1]
        top_x_norm = top_x / top_w
        top_y_norm = top_y / top_h
        fridge_x1_norm = fridge_x1 / door2_w
        fridge_y1_norm = fridge_y1 / door2_h
        fridge_x2_norm = fridge_x2 / door2_w
        fridge_y2_norm = fridge_y2 / door2_h
        fridge_width_norm = fridge_width / door2_w
        fridge_height_norm = fridge_height / door2_h
        fridge_center_x_norm = fridge_center_x / door2_w
        fridge_center_y_norm = fridge_center_y / door2_h
        
        # Predict normalized coordinates
        door2_x_norm, door2_y_norm = self.predict_normalized(
            top_x_norm, top_y_norm,
            fridge_x1_norm, fridge_y1_norm,
            fridge_x2_norm, fridge_y2_norm,
            fridge_width_norm, fridge_height_norm,
            fridge_center_x_norm, fridge_center_y_norm
        )
        
        # Denormalize to pixels
        door2_x = door2_x_norm * door2_w
        door2_y = door2_y_norm * door2_h
        
        return door2_x, door2_y
    
    def predict_batch(self, 
                     top_coords: np.ndarray,
                     fridge_bboxes: np.ndarray,
                     top_image_dims: tuple = None,
                     door2_image_dims: tuple = None) -> np.ndarray:
        """
        Predict multiple coordinates at once
        
        Args:
            top_coords: Array of shape (N, 2) with (x, y) coordinates in top view (pixels)
            fridge_bboxes: Array of shape (N, 4) or (N, 8) with fridge bbox data (pixels)
                          If (N, 4): (x1, y1, x2, y2) - width, height, center will be calculated
                          If (N, 8): (x1, y1, x2, y2, width, height, center_x, center_y)
            top_image_dims: Tuple (width, height) for top image (uses defaults if None)
            door2_image_dims: Tuple (width, height) for door2 image (uses defaults if None)
            
        Returns:
            Array of shape (N, 2) with (x, y) coordinates in door2 view (pixels)
        """
        # Use provided dimensions or defaults
        top_w, top_h = top_image_dims if top_image_dims else (self.top_width, self.top_height)
        door2_w, door2_h = door2_image_dims if door2_image_dims else (self.door2_width, self.door2_height)
        
        N = len(top_coords)
        
        # Prepare fridge features
        if fridge_bboxes.shape[1] == 4:
            # Calculate width, height, center from x1, y1, x2, y2
            x1, y1, x2, y2 = fridge_bboxes[:, 0], fridge_bboxes[:, 1], fridge_bboxes[:, 2], fridge_bboxes[:, 3]
            width = x2 - x1
            height = y2 - y1
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            fridge_features = np.column_stack([x1, y1, x2, y2, width, height, center_x, center_y])
        else:
            fridge_features = fridge_bboxes
        
        # Normalize inputs
        top_coords_norm = top_coords / np.array([top_w, top_h])
        fridge_features_norm = fridge_features / np.array([door2_w, door2_h] * 4)  # All features relative to door2
        
        # Combine inputs
        X = np.concatenate([top_coords_norm, fridge_features_norm], axis=1)
        
        # Apply standardization if it was used during training
        if self.apply_standardization:
            X_mean = self.stats['X_mean']
            X_std = self.stats['X_std']
            X = (X - X_mean) / X_std
        
        # Predict
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_pred = self.model(X_tensor).cpu().numpy()
        
        # Denormalize if standardization was applied
        if self.apply_standardization:
            y_mean = self.stats['y_mean']
            y_std = self.stats['y_std']
            y_pred = y_pred * y_std + y_mean
        
        # Convert from normalized [0,1] to pixels
        door2_coords = y_pred * np.array([door2_w, door2_h])
        
        return door2_coords
    
    def run_inference_on_data(self, X: np.ndarray, y: np.ndarray, stats: Dict = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on provided data (validation or real data)
        
        Args:
            X: Input features (N, 10) - normalized to [0, 1]
            y: Target coordinates (N, 2) - normalized to [0, 1] (ground truth)
            stats: Statistics dictionary (optional, uses self.stats if None)
            
        Returns:
            predictions: Predicted coordinates in pixels (N, 2)
            targets: Target coordinates in pixels (N, 2)
        """
        if stats is None:
            stats = self.stats
        
        # Apply standardization to X if it was used during training
        X_processed = X.copy()
        if self.apply_standardization:
            X_mean = stats['X_mean']
            X_std = stats['X_std']
            X_processed = (X_processed - X_mean) / X_std
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_processed).to(self.device)
        
        # Predict
        with torch.no_grad():
            y_pred_norm = self.model(X_tensor).cpu().numpy()
        
        # Denormalize if standardization was applied
        if self.apply_standardization:
            y_mean = stats['y_mean']
            y_std = stats['y_std']
            y_pred_norm = y_pred_norm * y_std + y_mean
        
        # y is already in normalized [0, 1] space
        y_norm = y
        
        # Convert normalized [0, 1] coordinates to pixels
        door2_width = stats.get('door2_width', self.door2_width)
        door2_height = stats.get('door2_height', self.door2_height)
        
        predictions_pixels = y_pred_norm * np.array([door2_width, door2_height])
        targets_pixels = y_norm * np.array([door2_width, door2_height])
        
        return predictions_pixels, targets_pixels
    
    def plot_inference_differences(self, predictions: np.ndarray, targets: np.ndarray, 
                                   save_path: str = 'inference_differences.png',
                                   title: str = 'Inference Results: Predicted vs Actual'):
        """
        Plot inference differences with different colors
        
        Args:
            predictions: Predicted coordinates in pixels (N, 2)
            targets: Target coordinates in pixels (N, 2)
            save_path: Path to save the plot
            title: Plot title
        """
        # Calculate errors
        errors = np.sqrt(np.sum((predictions - targets) ** 2, axis=1))
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Scatter plot: Predicted vs Actual (colored by error magnitude)
        ax1 = axes[0, 0]
        scatter = ax1.scatter(targets[:, 0], targets[:, 1], 
                             c=errors, cmap='RdYlGn_r', 
                             s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        ax1.set_xlabel('Actual X (pixels)', fontsize=12)
        ax1.set_ylabel('Actual Y (pixels)', fontsize=12)
        ax1.set_title('Actual Coordinates (colored by error)', fontsize=13)
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='Error (pixels)')
        
        # 2. Scatter plot: Predicted points
        ax2 = axes[0, 1]
        ax2.scatter(predictions[:, 0], predictions[:, 1], 
                   c=errors, cmap='RdYlGn_r', 
                   s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        ax2.set_xlabel('Predicted X (pixels)', fontsize=12)
        ax2.set_ylabel('Predicted Y (pixels)', fontsize=12)
        ax2.set_title('Predicted Coordinates (colored by error)', fontsize=13)
        ax2.grid(True, alpha=0.3)
        
        # 3. Error vectors (arrows showing difference)
        ax3 = axes[1, 0]
        # Sample points if too many (for clarity)
        n_points = len(predictions)
        if n_points > 200:
            indices = np.random.choice(n_points, 200, replace=False)
            pred_sample = predictions[indices]
            targ_sample = targets[indices]
            err_sample = errors[indices]
        else:
            pred_sample = predictions
            targ_sample = targets
            err_sample = errors
        
        # Draw arrows from actual to predicted
        for i in range(len(pred_sample)):
            dx = pred_sample[i, 0] - targ_sample[i, 0]
            dy = pred_sample[i, 1] - targ_sample[i, 1]
            color = plt.cm.RdYlGn_r(err_sample[i] / errors.max() if errors.max() > 0 else 0)
            ax3.arrow(targ_sample[i, 0], targ_sample[i, 1], dx, dy,
                     head_width=10, head_length=10, fc=color, ec=color, alpha=0.6, linewidth=1.5)
        
        ax3.scatter(targ_sample[:, 0], targ_sample[:, 1], 
                   c='blue', s=30, alpha=0.5, label='Actual', marker='o')
        ax3.scatter(pred_sample[:, 0], pred_sample[:, 1], 
                   c='red', s=30, alpha=0.5, label='Predicted', marker='x')
        ax3.set_xlabel('X (pixels)', fontsize=12)
        ax3.set_ylabel('Y (pixels)', fontsize=12)
        ax3.set_title('Error Vectors (Actual → Predicted)', fontsize=13)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Error distribution histogram
        ax4 = axes[1, 1]
        ax4.hist(errors, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax4.axvline(errors.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors.mean():.2f} px')
        ax4.axvline(np.median(errors), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(errors):.2f} px')
        ax4.set_xlabel('Error (pixels)', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Error Distribution', fontsize=13)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Inference difference plot saved to {save_path}")
        plt.close()
        
        # Print statistics
        print("\n" + "=" * 60)
        print("Inference Statistics:")
        print("=" * 60)
        print(f"Total samples: {len(predictions)}")
        print(f"Mean error: {errors.mean():.2f} pixels")
        print(f"Median error: {np.median(errors):.2f} pixels")
        print(f"Std error: {errors.std():.2f} pixels")
        print(f"Min error: {errors.min():.2f} pixels")
        print(f"Max error: {errors.max():.2f} pixels")
        print(f"MAE (X): {np.abs(predictions[:, 0] - targets[:, 0]).mean():.2f} pixels")
        print(f"MAE (Y): {np.abs(predictions[:, 1] - targets[:, 1]).mean():.2f} pixels")
        print(f"RMSE: {np.sqrt(np.mean(errors**2)):.2f} pixels")


def main():
    """Run inference on validation or real data with visualization"""
    
    # Configuration
    MODEL_PATH = 'coordinate_mapping_model.pth'
    DATA_DIR = './dataset'
    VAL_SPLIT = 0.2
    RANDOM_SEED = 42
    
    # Load model
    print("=" * 60)
    print("Loading Model")
    print("=" * 60)
    mapper = CoordinateMapper(MODEL_PATH)
    
    # Load dataset
    print("\n" + "=" * 60)
    print("Loading Dataset")
    print("=" * 60)
    X, y, stats = load_dataset(DATA_DIR)
    print(f"Loaded {len(X)} total samples")
    
    # Split into train and validation (same split as training)
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    val_size = int(len(X) * VAL_SPLIT)
    indices = np.random.permutation(len(X))
    val_indices = indices[:val_size]
    
    X_val = X[val_indices]
    y_val = y[val_indices]
    
    print(f"Using {len(X_val)} validation samples for inference")
    
    # Run inference on validation data
    print("\n" + "=" * 60)
    print("Running Inference on Validation Data")
    print("=" * 60)
    predictions, targets = mapper.run_inference_on_data(X_val, y_val, stats)
    
    # Plot inference differences
    print("\n" + "=" * 60)
    print("Generating Visualization")
    print("=" * 60)
    mapper.plot_inference_differences(
        predictions, targets,
        save_path='inference_validation_differences.png',
        title='Validation Set: Inference Results (Predicted vs Actual)'
    )
    
    # Also run on a sample of real data if available (using all data as "real")
    print("\n" + "=" * 60)
    print("Running Inference on Full Dataset (Real Data)")
    print("=" * 60)
    predictions_full, targets_full = mapper.run_inference_on_data(X, y, stats)
    
    # Plot inference differences for full dataset
    print("\n" + "=" * 60)
    print("Generating Visualization for Full Dataset")
    print("=" * 60)
    mapper.plot_inference_differences(
        predictions_full, targets_full,
        save_path='inference_full_differences.png',
        title='Full Dataset: Inference Results (Predicted vs Actual)'
    )
    
    # Example: Single prediction
    print("\n" + "=" * 60)
    print("Example: Single Point Prediction")
    print("=" * 60)
    
    # Example: top view coordinates and fridge bbox (all in pixels)
    top_x, top_y = 1964.83, 71.54  # Top view coordinates
    fridge_bbox = (360, 51, 2563, 1377)  # Fridge bbox: x1, y1, x2, y2
    
    door2_x, door2_y = mapper.predict(top_x, top_y, *fridge_bbox)
    
    print(f"\nInput (top view):")
    print(f"  Coordinates: ({top_x:.2f}, {top_y:.2f}) pixels")
    print(f"  Fridge bbox: {fridge_bbox} pixels")
    print(f"\nPredicted (door2 view):")
    print(f"  Coordinates: ({door2_x:.2f}, {door2_y:.2f}) pixels")
    
    print("\n" + "=" * 60)
    print("Inference Complete!")
    print("=" * 60)
    print("Generated plots:")
    print("  - inference_validation_differences.png")
    print("  - inference_full_differences.png")


if __name__ == '__main__':
    main()