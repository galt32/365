import numpy as np
import pickle
import json
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

DATASET_DIR = './dataset'
OUTPUT_DIR = './models2'
EPOCHS = 300
BATCH_SIZE = 32
LEARNING_RATE = 0.001
VAL_SIZE = 0.1
TEST_SIZE = 0.2
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

class CoordTransformNet(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        self.pos_branch = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU()
        )
        self.ctx_branch = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU()
        )
        self.scale_net = nn.Linear(hidden_dim // 2, hidden_dim // 2)
        self.shift_net = nn.Linear(hidden_dim // 2, hidden_dim // 2)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, x):
        pos = x[:, :2]      # top_x, top_y
        bbox = x[:, 2:]     # refr center_x, center_y, width, height

        pos_feat = self.pos_branch(pos)
        ctx_feat = self.ctx_branch(bbox)

        scale = self.scale_net(ctx_feat)
        shift = self.shift_net(ctx_feat)
        modulated = pos_feat * (1 + scale) + shift

        return self.output(modulated)

X_full = np.load(os.path.join(DATASET_DIR, 'X.npy'))
y = np.load(os.path.join(DATASET_DIR, 'y.npy'))

# [top_x, top_y, center_x, center_y, width, height]
X = X_full[:, [0, 1, 8, 9, 6, 7]]

with open(os.path.join(DATASET_DIR, 'stats.pkl'), 'rb') as f:
    stats = pickle.load(f)

door2_w = stats.get('door2_width', 1920)
door2_h = stats.get('door2_height', 1080)

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
val_ratio = VAL_SIZE / (1 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=val_ratio, random_state=RANDOM_STATE
)

scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))


X_train_t = torch.FloatTensor(X_train_scaled)
y_train_t = torch.FloatTensor(y_train)
X_val_t = torch.FloatTensor(X_val_scaled)
y_val_t = torch.FloatTensor(y_val)
X_test_t = torch.FloatTensor(X_test_scaled)
y_test_t = torch.FloatTensor(y_test)

model = CoordTransformNet(input_dim=6, hidden_dim=64)
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

train_losses = []
val_losses = []
best_val_loss = float('inf')
best_state = None
patience = 0
max_patience = 50

start_time = time.time()

for epoch in range(EPOCHS):
    # Training
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # Vali
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, y_val_t).item()
    val_losses.append(val_loss)

    scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
        patience = 0
    else:
        patience += 1

    if patience >= max_patience:
        print(f"Epoch {epoch+1}: train={train_loss:.6f}, val={val_loss:.6f} [EARLY STOP]")
        break

    if (epoch + 1) % 50 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}: train={train_loss:.6f}, val={val_loss:.6f}")

if best_state:
    model.load_state_dict(best_state)

torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_mean': scaler.mean_,
    'scaler_scale': scaler.scale_,
    'door2_w': door2_w,
    'door2_h': door2_h
}, os.path.join(OUTPUT_DIR, 'coord_transform.pth'))
print(f"Model saved to {OUTPUT_DIR}/coord_transform.pth")

def predict_coordinate(top_x, top_y, fridge_center_x, fridge_center_y,
                       fridge_width, fridge_height):

    features = np.array([[
        float(top_x),
        float(top_y),
        float(fridge_center_x),
        float(fridge_center_y),
        float(fridge_width),
        float(fridge_height),
    ]])

    # Scale
    features_scaled = scaler.transform(features)
    features_t = torch.FloatTensor(features_scaled)

    # Predict
    model.eval()
    with torch.no_grad():
        pred = model(features_t).numpy()[0]

    door2_x_norm = float(np.clip(pred[0], 0.0, 1.0))
    door2_y_norm = float(np.clip(pred[1], 0.0, 1.0))
    return door2_x_norm, door2_y_norm

example_top_x, example_top_y = 0.5, 0.5  
example_bbox = [0.4167, 0.3704, 0.1042, 0.2778]  

pred_x, pred_y = predict_coordinate(
    example_top_x, example_top_y,
    example_bbox[0], example_bbox[1],
    example_bbox[2], example_bbox[3]
)

print(f"\nExample prediction:")
print(f"  Input: top=({example_top_x}, {example_top_y}), bbox={example_bbox}")
print(f"  Output (normalized): door2=({pred_x:.6f}, {pred_y:.6f})")

print("\n" + "="*70)
print("DONE!")
print("="*70)
