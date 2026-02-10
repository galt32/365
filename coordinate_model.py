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
    def __init__(self, input_dim=10, hidden_dims=[128, 64, 32], output_dim=2):
        super().__init__()
        dims = [input_dim] + hidden_dims
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU(), nn.Dropout(0.1)]
        self.net = nn.Sequential(*layers, nn.Linear(hidden_dims[-1], output_dim))

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class Trainer:
    """Model trainer for normalized coordinates"""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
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
        self.model.load_state_dict(torch.load('best_model.pth'))
    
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


if __name__ == '__main__':
    main()