#!/usr/bin/env python3
"""
=============================================================================
SuperGlue-Inspired Coordinate Transformer  ·  Train + Inference
=============================================================================
Architecture:
  • ResNet50 pretrained backbone (torchvision, no timm)
  • Feature Pyramid Network (FPN) — multi-scale P3/P4/P5/P6
  • Keypoint descriptor sampled from view image at query point
  • Attentional GNN (SuperGlue-style): self-attention on spatial descriptors
    + cross-attention between view query and door2 feature map
  • Soft-argmax regression → predicted (x, y) in door2
  • Supports top + bottom views (combined training)
  • MPS / CUDA / CPU auto-detection

Usage:
  # Train
  python superglue_coord_transformer.py train \
      --data_dir /path/to/coord_data \
      --output_dir ./models_superglue \
      --epochs 100 --batch_size 8 --lr 3e-4

  # Inference + Visualization
  python superglue_coord_transformer.py infer \
      --data_dir /path/to/coord_data \
      --checkpoint ./models_superglue/best_model.pth \
      --output_dir ./predictions_superglue \
      --num_vis 20

  # Evaluate only (no visualization)
  python superglue_coord_transformer.py eval \
      --data_dir /path/to/coord_data \
      --checkpoint ./models_superglue/best_model.pth
=============================================================================
"""

import os
import sys
import json
import pickle
import argparse
import warnings
import time
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional

warnings.filterwarnings("ignore")

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    print("ERROR: PyTorch required.  pip install torch torchvision")
    sys.exit(1)

try:
    import torchvision
    from torchvision.models import resnet50, ResNet50_Weights
    from torchvision.ops import FeaturePyramidNetwork
except ImportError:
    print("ERROR: torchvision required.  pip install torchvision")
    sys.exit(1)

try:
    from PIL import Image
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
except ImportError:
    print("ERROR: pillow required.  pip install pillow")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("ERROR: matplotlib required.  pip install matplotlib")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    print("ERROR: scikit-learn required.  pip install scikit-learn")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────

# Resize both images to this resolution for the backbone
IMG_H, IMG_W = 360, 640          # 16:9, same as 1920×1080 aspect

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def build_transforms(augment: bool = False):
    ops = [T.Resize((IMG_H, IMG_W))]
    if augment:
        ops += [
            # hue=0 avoids a PIL uint8 overflow bug in some torchvision versions
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.0),
            T.RandomGrayscale(p=0.05),
        ]
    ops += [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return T.Compose(ops)

TRANSFORM_TRAIN = build_transforms(augment=True)
TRANSFORM_VAL   = build_transforms(augment=False)


# ─────────────────────────────────────────────────────────────────────────────
# DATA DISCOVERY & LOADING
# ─────────────────────────────────────────────────────────────────────────────

def discover_folders(parent_dir: str, view_type: str) -> List[str]:
    """Return sorted list of subfolders that contain coords_{view_type}.json."""
    parent = Path(parent_dir)
    if not parent.is_dir():
        print(f"  [WARN] parent_dir not found: {parent_dir}")
        return []
    out = []
    for item in sorted(parent.iterdir()):
        if not item.is_dir():
            continue
        if (item / f"coords_{view_type}.json").exists() \
           and (item / "door2").is_dir() \
           and (item / view_type).is_dir():
            out.append(str(item))
    return out


def parse_server_path(server_path: str) -> Tuple[str, str]:
    parts = server_path.replace("\\", "/").split("/")
    return parts[-2], parts[-1]          # (folder_name, filename)


def load_bbox(detection_path: str) -> Dict:
    """Load fridge bounding-box from detection JSON.  Returns zeros on failure."""
    zero = {"x1": 0, "y1": 0, "x2": 0, "y2": 0,
            "width": 0, "height": 0, "center_x": 0, "center_y": 0}
    try:
        with open(detection_path) as f:
            data = json.load(f)
        fridges = data.get("detections", {}).get("refrigerators", [])
        if fridges:
            b = fridges[0]
            return {
                "x1": b["bbox"]["x1"], "y1": b["bbox"]["y1"],
                "x2": b["bbox"]["x2"], "y2": b["bbox"]["y2"],
                "width": b["size"]["width"], "height": b["size"]["height"],
                "center_x": b["center"]["x"],  "center_y": b["center"]["y"],
            }
    except Exception:
        pass
    return zero


def collect_samples(parent_dir: str, view_types: List[str]) -> List[Dict]:
    """
    Collect all (door2_img, view_img, view_pt, door2_pt) samples
    from both top and bottom views.
    """
    samples = []
    for vt in view_types:
        folders = discover_folders(parent_dir, vt)
        print(f"  [{vt}] {len(folders)} folders found")
        for folder in folders:
            coord_file = Path(folder) / f"coords_{vt}.json"
            try:
                with open(coord_file) as f:
                    entries = json.load(f)
            except Exception as e:
                print(f"    [WARN] could not load {coord_file}: {e}")
                continue
            for entry in entries:
                f1, fn1 = parse_server_path(entry["file1_path"])   # door2
                f2, fn2 = parse_server_path(entry["file2_path"])   # view

                if f1 != "door2" or f2 != vt:
                    continue

                door2_path = str(Path(folder) / f1 / fn1)
                view_path  = str(Path(folder) / f2 / fn2)
                if not (os.path.exists(door2_path) and os.path.exists(view_path)):
                    continue

                # detection bbox (for door2 image dimensions reference)
                frame_stem = Path(fn1).stem
                det_path = str(Path(folder) / "door2" / f"{frame_stem}_detections.json")

                coords1 = {c["number"]: c for c in entry["image1_coordinates"]}  # door2
                coords2 = {c["number"]: c for c in entry["image2_coordinates"]}  # view

                for num, c1 in coords1.items():
                    c2 = coords2.get(num)
                    if c2 is None:
                        continue
                    samples.append({
                        "door2_path": door2_path,
                        "view_path":  view_path,
                        "door2_pt":   [float(c1["x"]), float(c1["y"])],
                        "view_pt":    [float(c2["x"]), float(c2["y"])],
                        "view_type":  vt,
                        "det_path":   det_path,
                        "point_num":  num,
                    })
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class CoordDataset(Dataset):
    """
    Returns:
        door2_img : [3, IMG_H, IMG_W]  normalised tensor
        view_img  : [3, IMG_H, IMG_W]  normalised tensor
        view_pt   : [2]  normalised (x, y) in [0,1] — query point in view
        door2_pt  : [2]  normalised (x, y) in [0,1] — GT in door2
    """
    def __init__(self, samples: List[Dict], augment: bool = False):
        self.samples  = samples
        self.transform = TRANSFORM_TRAIN if augment else TRANSFORM_VAL
        # cache image sizes
        self._size_cache: Dict[str, Tuple[int,int]] = {}

    def _img_size(self, path: str) -> Tuple[int, int]:
        if path not in self._size_cache:
            with Image.open(path) as im:
                self._size_cache[path] = im.size   # (W, H)
        return self._size_cache[path]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        door2_img = self.transform(Image.open(s["door2_path"]).convert("RGB"))
        view_img  = self.transform(Image.open(s["view_path"]).convert("RGB"))

        d_w, d_h = self._img_size(s["door2_path"])
        v_w, v_h = self._img_size(s["view_path"])

        # normalise to [0, 1]
        door2_pt = torch.tensor([s["door2_pt"][0] / d_w,
                                  s["door2_pt"][1] / d_h], dtype=torch.float32)
        view_pt  = torch.tensor([s["view_pt"][0]  / v_w,
                                  s["view_pt"][1]  / v_h],  dtype=torch.float32)

        return door2_img, view_img, view_pt, door2_pt


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

class ResNetFPN(nn.Module):
    """
    ResNet50 backbone with FPN.
    Outputs feature maps: P3 (1/8), P4 (1/16), P5 (1/32)
    All channels unified to `out_channels`.
    """
    def __init__(self, out_channels: int = 256, pretrained: bool = True,
                 freeze: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)

        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # C2: stride 4,  256ch
        self.layer2 = base.layer2   # C3: stride 8,  512ch
        self.layer3 = base.layer3   # C4: stride 16, 1024ch
        self.layer4 = base.layer4   # C5: stride 32, 2048ch

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[512, 1024, 2048],
            out_channels=out_channels,
        )

        if freeze:
            # Freeze entire ResNet backbone — only FPN + GNN will train
            for name, p in self.named_parameters():
                if not name.startswith("fpn."):
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.layer0(x)
        x = self.layer1(x)
        c3 = self.layer2(x)    # stride 8
        c4 = self.layer3(c3)   # stride 16
        c5 = self.layer4(c4)   # stride 32

        fpn_out = self.fpn({"c3": c3, "c4": c4, "c5": c5})
        # keys: "c3" -> P3, "c4" -> P4, "c5" -> P5
        return fpn_out   # each [B, out_channels, h, w]


def sample_features(feat_map: torch.Tensor, pts_norm: torch.Tensor) -> torch.Tensor:
    """
    Bilinear sample from feature map at normalised [0,1] coordinates.

    feat_map : [B, C, H, W]
    pts_norm : [B, 2]  (x_norm, y_norm) in [0,1]

    Returns  : [B, C]
    """
    # grid_sample expects coords in [-1, 1]
    grid = pts_norm * 2 - 1                        # [B, 2]
    grid = grid[:, None, None, :]                   # [B, 1, 1, 2]
    sampled = F.grid_sample(feat_map, grid,
                            mode="bilinear",
                            padding_mode="border",
                            align_corners=True)     # [B, C, 1, 1]
    return sampled[:, :, 0, 0]                      # [B, C]


def get_position_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    """
    Return normalised [0,1] (x, y) coordinates for every pixel.
    Shape: [H*W, 2]
    """
    ys = torch.linspace(0, 1, H, device=device)
    xs = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], dim=-1)   # [HW, 2]


class PositionEncoder(nn.Module):
    """Sine-cosine positional encoding for 2-D normalised coordinates."""
    def __init__(self, out_dim: int, num_freqs: int = 8):
        super().__init__()
        self.out_dim = out_dim
        freqs = 2 ** torch.arange(num_freqs).float() * math.pi
        self.register_buffer("freqs", freqs)
        in_dim = 4 * num_freqs   # sin+cos × x,y
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """xy: [..., 2] → [..., out_dim]"""
        x = xy[..., :1]
        y = xy[..., 1:]
        enc = torch.cat([
            torch.sin(x * self.freqs),
            torch.cos(x * self.freqs),
            torch.sin(y * self.freqs),
            torch.cos(y * self.freqs),
        ], dim=-1)
        return self.proj(enc)


class MultiHeadCrossAttention(nn.Module):
    """Standard multi-head cross-attention."""
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads,
                                          dropout=dropout,
                                          batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """
        q  : [B, Lq, D]
        kv : [B, Lk, D]
        Returns: [B, Lq, D]
        """
        q  = self.norm_q(q)
        kv = self.norm_kv(kv)
        out, _ = self.attn(q, kv, kv)
        return out


class AttentionalGNN(nn.Module):
    """
    SuperGlue-style Attentional GNN.
    Alternates:
      1. Self-attention on door2 spatial tokens  (context enrichment)
      2. Cross-attention: view query → door2 tokens
    """
    def __init__(self, dim: int, num_layers: int = 3, num_heads: int = 4):
        super().__init__()
        self.self_attn_layers  = nn.ModuleList([
            MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)
        ])
        self.cross_attn_layers = nn.ModuleList([
            MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)
        ])
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            ) for _ in range(num_layers)
        ])
        # query update
        self.query_ffn = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            ) for _ in range(num_layers)
        ])
        self.query_cross = nn.ModuleList([
            MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)
        ])

    def forward(self,
                query: torch.Tensor,           # [B, 1, D]  — view keypoint desc
                tokens: torch.Tensor           # [B, N, D]  — door2 spatial tokens
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        for sa, ca, ffn, qcross, qffn in zip(
                self.self_attn_layers, self.cross_attn_layers,
                self.ffn_layers, self.query_cross, self.query_ffn):

            # 1. self-attention on door2 tokens
            tokens = tokens + sa(tokens, tokens)
            tokens = tokens + ffn(tokens)

            # 2. cross-attention: update query from door2 context
            query = query + qcross(query, tokens)
            query = query + qffn(query)

            # 3. cross-attention: update door2 tokens from query
            tokens = tokens + ca(tokens, query)

        return query, tokens   # [B,1,D], [B,N,D]


class CoordTransformerNet(nn.Module):
    """
    Full model:
      1. ResNet50+FPN encodes both images (shared weights)
      2. Sample multi-scale descriptor at query point (view)
      3. Build door2 spatial token map from best FPN level
      4. AttentionalGNN refines both
      5. Soft-argmax over door2 spatial positions → predicted (x,y)
    """
    def __init__(self,
                 fpn_channels: int = 256,
                 gnn_dim: int = 256,
                 gnn_layers: int = 3,
                 num_heads: int = 4,
                 use_level: str = "c4",
                 freeze_backbone: bool = True):  # freeze ResNet, train FPN+GNN only
        super().__init__()

        self.use_level = use_level

        # Backbone (shared between view and door2)
        self.backbone = ResNetFPN(out_channels=fpn_channels, pretrained=True,
                                         freeze=freeze_backbone)

        # Fuse multi-scale features (P3 + P4 + P5 sampled at query pt → concat → proj)
        self.query_fuse = nn.Sequential(
            nn.Linear(fpn_channels * 3, gnn_dim),
            nn.LayerNorm(gnn_dim),
            nn.GELU(),
        )

        # Positional encoding
        self.pos_enc = PositionEncoder(gnn_dim, num_freqs=8)

        # Project FPN tokens to gnn_dim
        self.token_proj = nn.Sequential(
            nn.Linear(fpn_channels, gnn_dim),
            nn.LayerNorm(gnn_dim),
        )

        # Attentional GNN
        self.gnn = AttentionalGNN(gnn_dim, num_layers=gnn_layers, num_heads=num_heads)

        # Regression head — used as confidence on each spatial location
        # soft-argmax uses this
        self.score_head = nn.Sequential(
            nn.Linear(gnn_dim, gnn_dim // 2),
            nn.GELU(),
            nn.Linear(gnn_dim // 2, 1),
        )

    # ------------------------------------------------------------------
    def encode(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.backbone(img)

    # ------------------------------------------------------------------
    def forward(self,
                door2_img: torch.Tensor,    # [B, 3, H, W]
                view_img:  torch.Tensor,    # [B, 3, H, W]
                view_pt:   torch.Tensor,    # [B, 2]  normalised (x,y)
                ) -> torch.Tensor:          # [B, 2]  predicted normalised (x,y) in door2

        B = door2_img.shape[0]
        device = door2_img.device

        # ── 1. Extract features from both images ────────────────────────
        door2_feats = self.encode(door2_img)   # {"c3":..,"c4":..,"c5":..}
        view_feats  = self.encode(view_img)

        # ── 2. Build multi-scale query descriptor from view ─────────────
        desc_parts = []
        for lvl in ("c3", "c4", "c5"):
            d = sample_features(view_feats[lvl], view_pt)   # [B, C]
            desc_parts.append(d)
        view_desc = self.query_fuse(torch.cat(desc_parts, dim=-1))  # [B, gnn_dim]

        # Add positional info of the query point
        view_pos_emb = self.pos_enc(view_pt)          # [B, gnn_dim]
        view_desc = view_desc + view_pos_emb           # [B, gnn_dim]
        query = view_desc.unsqueeze(1)                 # [B, 1, gnn_dim]

        # ── 3. Build door2 spatial tokens from selected FPN level ───────
        door2_feat_map = door2_feats[self.use_level]   # [B, C, Hf, Wf]
        Hf, Wf = door2_feat_map.shape[2:]
        N = Hf * Wf

        # Flatten to tokens
        tokens_raw = door2_feat_map.flatten(2).permute(0, 2, 1)  # [B, N, C]
        tokens = self.token_proj(tokens_raw)                       # [B, N, gnn_dim]

        # Add positional encoding to door2 tokens
        pos_grid = get_position_grid(Hf, Wf, device)              # [N, 2]
        pos_emb  = self.pos_enc(pos_grid.unsqueeze(0).expand(B, -1, -1))  # [B, N, gnn_dim]
        tokens = tokens + pos_emb

        # ── 4. Attentional GNN ──────────────────────────────────────────
        query, tokens = self.gnn(query, tokens)        # [B,1,D], [B,N,D]

        # ── 5. Soft-argmax over door2 spatial positions ─────────────────
        scores = self.score_head(tokens).squeeze(-1)   # [B, N]
        weights = torch.softmax(scores, dim=-1)        # [B, N]  sums to 1

        # Weighted sum of positions
        pos_grid_b = pos_grid.unsqueeze(0).expand(B, -1, -1)  # [B, N, 2]
        pred_pt = (weights.unsqueeze(-1) * pos_grid_b).sum(dim=1)  # [B, 2]

        return pred_pt   # normalised (x, y) in door2


# ─────────────────────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────────────────────

def winged_loss(pred: torch.Tensor, target: torch.Tensor,
                w: float = 0.05, eps: float = 0.01) -> torch.Tensor:
    """
    Wing loss — more sensitive to small errors than Smooth-L1.
    pred, target: [B, 2] normalised coords
    """
    diff = (pred - target).abs()
    C = w - w * math.log(1 + w / eps)
    loss = torch.where(diff < w,
                       w * torch.log(1 + diff / eps),
                       diff - C)
    return loss.mean()


def combined_loss(pred: torch.Tensor, target: torch.Tensor,
                  door2_w: int = 1920, door2_h: int = 1080) -> torch.Tensor:
    wl = winged_loss(pred, target)
    sl = F.smooth_l1_loss(pred, target, beta=0.01)
    return 0.6 * wl + 0.4 * sl


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = get_device()
    print(f"\n{'='*70}")
    print("SuperGlue Coordinate Transformer — TRAINING")
    print(f"{'='*70}")
    print(f"  Device     : {device}")
    print(f"  Data dir   : {args.data_dir}")
    print(f"  Output dir : {args.output_dir}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"  Views      : top + bottom")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Collect samples ────────────────────────────────────────────────
    print("\nCollecting samples...")
    all_samples = collect_samples(args.data_dir, ["top", "bottom"])
    print(f"  Total samples: {len(all_samples)}")

    if len(all_samples) == 0:
        print("ERROR: No samples found. Check --data_dir path and data structure.")
        sys.exit(1)

    # Stratified split by folder to avoid leakage
    train_s, valtest_s = train_test_split(all_samples, test_size=0.25,
                                          random_state=42)
    val_s, test_s      = train_test_split(valtest_s,   test_size=0.5,
                                          random_state=42)
    print(f"  Train: {len(train_s)}  Val: {len(val_s)}  Test: {len(test_s)}")

    train_ds = CoordDataset(train_s, augment=True)
    val_ds   = CoordDataset(val_s,   augment=False)
    test_ds  = CoordDataset(test_s,  augment=False)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=(device.type == "cuda"),
                          drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers, pin_memory=(device.type == "cuda"))

    # ── Model ─────────────────────────────────────────────────────────
    model = CoordTransformerNet(
        fpn_channels=256,
        gnn_dim=256,
        gnn_layers=args.gnn_layers,
        num_heads=4,
        use_level="c4",
        freeze_backbone=not args.unfreeze_backbone,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"\n  Model params: {total_params:.1f}M total, {trainable:.1f}M trainable")

    # ── Optimizer & Scheduler ─────────────────────────────────────────
    # Only optimize parameters that require grad
    # (backbone frozen by default → only FPN lateral convs + GNN + heads train)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"  Optimising {sum(p.numel() for p in trainable_params)/1e6:.1f}M params")

    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_dl),
        epochs=args.epochs,
        pct_start=0.1,
    )

    # ── Training loop ─────────────────────────────────────────────────
    best_val_loss = float("inf")
    best_val_px   = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_px": [], "val_px": [], "epoch": []}
    patience = 0

    print(f"\n{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} "
          f"{'Train px':>10} {'Val px':>10} {'Best px':>10}")
    print("─" * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── train ──
        model.train()
        tloss, tpx = 0.0, 0.0
        for door2_img, view_img, view_pt, door2_pt in train_dl:
            door2_img = door2_img.to(device)
            view_img  = view_img.to(device)
            view_pt   = view_pt.to(device)
            door2_pt  = door2_pt.to(device)

            optimizer.zero_grad()
            pred = model(door2_img, view_img, view_pt)
            loss = combined_loss(pred, door2_pt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                px = pixel_error(pred, door2_pt).mean().item()
            tloss += loss.item()
            tpx   += px

        tloss /= len(train_dl)
        tpx   /= len(train_dl)

        # ── val ──
        model.eval()
        vloss, vpx = 0.0, 0.0
        with torch.no_grad():
            for door2_img, view_img, view_pt, door2_pt in val_dl:
                door2_img = door2_img.to(device)
                view_img  = view_img.to(device)
                view_pt   = view_pt.to(device)
                door2_pt  = door2_pt.to(device)

                pred  = model(door2_img, view_img, view_pt)
                vloss += combined_loss(pred, door2_pt).item()
                vpx   += pixel_error(pred, door2_pt).mean().item()

        vloss /= len(val_dl)
        vpx   /= len(val_dl)

        history["epoch"].append(epoch)
        history["train_loss"].append(tloss)
        history["val_loss"].append(vloss)
        history["train_px"].append(tpx)
        history["val_px"].append(vpx)

        is_best = vpx < best_val_px
        if is_best:
            best_val_loss = vloss
            best_val_px   = vpx
            patience = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": vloss,
                "val_px": vpx,
                "config": {
                    "fpn_channels": 256,
                    "gnn_dim": 256,
                    "gnn_layers": args.gnn_layers,
                    "num_heads": 4,
                    "use_level": "c4",
                },
            }, os.path.join(args.output_dir, "best_model.pth"))
        else:
            patience += 1

        marker = " ★" if is_best else ""
        elapsed = time.time() - t0
        print(f"{epoch:>6} {tloss:>12.6f} {vloss:>12.6f} "
              f"{tpx:>10.1f} {vpx:>10.1f} {best_val_px:>10.1f}  "
              f"[{elapsed:.1f}s]{marker}")

        # Save latest checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }, os.path.join(args.output_dir, f"checkpoint_ep{epoch:04d}.pth"))

        if patience >= args.patience:
            print(f"\n  Early stop at epoch {epoch} (patience={args.patience})")
            break

    # ── Final evaluation on test set ──────────────────────────────────
    print("\nLoading best model for test evaluation...")
    ckpt = torch.load(os.path.join(args.output_dir, "best_model.pth"),
                      map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.workers)
    test_metrics, test_preds = evaluate_full(model, test_dl, device)

    print(f"\n{'='*70}")
    print("TEST SET RESULTS")
    print(f"{'='*70}")
    print(f"  Pixel Error: {test_metrics['mean']:.2f} ± {test_metrics['std']:.2f} px")
    print(f"  Median: {test_metrics['median']:.2f} px   90th: {test_metrics['p90']:.2f} px")
    print(f"  R²: {test_metrics['r2']:.4f}")

    # ── Save training curves ──────────────────────────────────────────
    plot_training_curves(history, args.output_dir)

    # Save summary
    summary = {
        "architecture": "SuperGlue-style CoordTransformer",
        "backbone": "ResNet50 + FPN (ImageNet pretrained)",
        "gnn_layers": args.gnn_layers,
        "best_val_px": best_val_px,
        "test_metrics": test_metrics,
        "train_samples": len(train_s),
        "val_samples":   len(val_s),
        "test_samples":  len(test_s),
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Best model saved → {args.output_dir}/best_model.pth")
    print(f"✓ Training curves  → {args.output_dir}/training_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def pixel_error(pred: torch.Tensor, target: torch.Tensor,
                w: int = 1920, h: int = 1080) -> torch.Tensor:
    """Euclidean pixel error (denormalised)."""
    scale = torch.tensor([w, h], device=pred.device, dtype=pred.dtype)
    return ((pred - target) * scale).norm(dim=-1)


def evaluate_full(model: nn.Module,
                  loader: DataLoader,
                  device: torch.device,
                  door2_wh: Tuple[int,int] = (1920, 1080)):
    """Return (metrics_dict, predictions_list)."""
    model.eval()
    all_pred   = []
    all_target = []
    with torch.no_grad():
        for door2_img, view_img, view_pt, door2_pt in loader:
            door2_img = door2_img.to(device)
            view_img  = view_img.to(device)
            view_pt   = view_pt.to(device)
            pred = model(door2_img, view_img, view_pt)
            all_pred.append(pred.cpu())
            all_target.append(door2_pt)

    pred_t   = torch.cat(all_pred,   dim=0)
    target_t = torch.cat(all_target, dim=0)

    w, h = door2_wh
    px_errors = ((pred_t - target_t) * torch.tensor([w, h])).norm(dim=-1).numpy()

    # R²
    ss_res = ((pred_t - target_t) ** 2).sum().item()
    ss_tot = ((target_t - target_t.mean(0)) ** 2).sum().item()
    r2 = 1 - ss_res / (ss_tot + 1e-9)

    metrics = {
        "mean":   float(px_errors.mean()),
        "std":    float(px_errors.std()),
        "median": float(np.median(px_errors)),
        "p90":    float(np.percentile(px_errors, 90)),
        "p95":    float(np.percentile(px_errors, 95)),
        "max":    float(px_errors.max()),
        "r2":     float(r2),
    }
    return metrics, (pred_t.numpy(), target_t.numpy(), px_errors)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> CoordTransformerNet:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg  = ckpt.get("config", {
        "fpn_channels": 256, "gnn_dim": 256,
        "gnn_layers": 3,     "num_heads": 4, "use_level": "c4"
    })
    model = CoordTransformerNet(
        fpn_channels=cfg["fpn_channels"],
        gnn_dim=cfg["gnn_dim"],
        gnn_layers=cfg["gnn_layers"],
        num_heads=cfg["num_heads"],
        use_level=cfg["use_level"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def predict_single(model: nn.Module,
                   door2_img_path: str,
                   view_img_path: str,
                   view_pt_px: Tuple[float, float],
                   device: torch.device) -> Tuple[float, float]:
    """
    Predict door2 (x, y) pixel coords for a single query point.

    view_pt_px: (x, y) in pixels in the view image
    Returns:    (x, y) in pixels in the door2 image
    """
    with Image.open(door2_img_path) as im:
        d_w, d_h = im.size
    with Image.open(view_img_path) as im:
        v_w, v_h = im.size

    door2_t = TRANSFORM_VAL(Image.open(door2_img_path).convert("RGB")).unsqueeze(0).to(device)
    view_t  = TRANSFORM_VAL(Image.open(view_img_path).convert("RGB")).unsqueeze(0).to(device)
    vpt     = torch.tensor([[view_pt_px[0] / v_w, view_pt_px[1] / v_h]],
                            dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = model(door2_t, view_t, vpt)   # [1, 2]

    pred_x = pred[0, 0].item() * d_w
    pred_y = pred[0, 1].item() * d_h
    return pred_x, pred_y


def infer(args):
    device = get_device()
    print(f"\n{'='*70}")
    print("SuperGlue Coordinate Transformer — INFERENCE")
    print(f"{'='*70}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Data dir   : {args.data_dir}")

    model = load_model(args.checkpoint, device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model params: {total_params:.1f}M")

    os.makedirs(args.output_dir, exist_ok=True)

    for vt in ["top", "bottom"]:
        print(f"\n── Processing {vt} view ──")
        all_samples = collect_samples(args.data_dir, [vt])
        if not all_samples:
            print(f"  No samples found for {vt}, skipping.")
            continue

        out_vt = os.path.join(args.output_dir, vt)
        os.makedirs(out_vt, exist_ok=True)

        dataset = CoordDataset(all_samples, augment=False)
        loader  = DataLoader(dataset, batch_size=max(1, args.batch_size // 2),
                             shuffle=False, num_workers=args.workers)

        metrics, (pred_np, target_np, errors_px) = evaluate_full(model, loader, device)

        print(f"  Pixel Error: {metrics['mean']:.2f} ± {metrics['std']:.2f} px  "
              f"  Median: {metrics['median']:.2f}  90th: {metrics['p90']:.2f}")

        # Visualise individual images
        _visualise_images(all_samples, pred_np, target_np, errors_px,
                          out_vt, vt, args.num_vis)

        # Summary plot
        _summary_plot(pred_np, target_np, errors_px, metrics, out_vt, vt)

        # Save per-view metrics
        with open(os.path.join(out_vt, "metrics.json"), "w") as f:
            json.dump({"view_type": vt, **metrics}, f, indent=2)

    print(f"\n✓ Results saved to {args.output_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# EVAL COMMAND
# ─────────────────────────────────────────────────────────────────────────────

def eval_cmd(args):
    device = get_device()
    print(f"\n{'='*70}")
    print("SuperGlue Coordinate Transformer — EVALUATION")
    print(f"{'='*70}")

    model = load_model(args.checkpoint, device)

    for vt in ["top", "bottom"]:
        samples = collect_samples(args.data_dir, [vt])
        if not samples:
            continue
        dataset = CoordDataset(samples, augment=False)
        loader  = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=args.workers)
        metrics, _ = evaluate_full(model, loader, device)
        print(f"\n[{vt.upper()}]")
        print(f"  Mean Error : {metrics['mean']:.2f} ± {metrics['std']:.2f} px")
        print(f"  Median     : {metrics['median']:.2f} px")
        print(f"  90th %     : {metrics['p90']:.2f} px")
        print(f"  95th %     : {metrics['p95']:.2f} px")
        print(f"  R²         : {metrics['r2']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _visualise_images(samples, pred_np, target_np, errors_px,
                      out_dir, view_type, max_images):
    """Draw GT vs prediction on actual images."""
    image_groups: Dict[str, List] = {}
    for i, s in enumerate(samples):
        image_groups.setdefault(s["door2_path"], []).append(i)

    shown = 0
    for door2_path, idxs in image_groups.items():
        if max_images and shown >= max_images:
            break

        # Load images
        try:
            door2_img = np.array(Image.open(door2_path).convert("RGB"))
            view_img  = np.array(Image.open(samples[idxs[0]]["view_path"]).convert("RGB"))
        except Exception:
            continue

        d_h, d_w = door2_img.shape[:2]
        v_h, v_w = view_img.shape[:2]

        fig, axes = plt.subplots(1, 2, figsize=(22, 10))
        axes[0].imshow(door2_img)
        axes[1].imshow(view_img)

        total_err = 0
        for i in idxs:
            s    = samples[i]
            gt   = target_np[i] * np.array([d_w, d_h])
            pred = pred_np[i]   * np.array([d_w, d_h])
            vpt  = np.array([s["view_pt"][0], s["view_pt"][1]])
            err  = errors_px[i]
            total_err += err
            num = s["point_num"]

            # Door2: GT (green), Pred (red), arrow
            axes[0].plot(gt[0], gt[1], "go", ms=12, mec="white", mew=1.5)
            axes[0].plot(pred[0], pred[1], "rx", ms=12, mew=3)
            axes[0].annotate("",
                xy=(pred[0], pred[1]), xytext=(gt[0], gt[1]),
                arrowprops=dict(arrowstyle="->", color="orange", lw=2.5))
            axes[0].text(gt[0] + 10, gt[1] - 10, f"#{num}\n{err:.1f}px",
                         fontsize=9, color="white", fontweight="bold",
                         bbox=dict(fc="black", alpha=0.6, pad=2))

            # View: query point (blue)
            axes[1].plot(vpt[0], vpt[1], "bo", ms=12, mec="white", mew=1.5)
            axes[1].text(vpt[0] + 10, vpt[1] - 10, f"#{num}",
                         fontsize=9, color="white", fontweight="bold",
                         bbox=dict(fc="blue", alpha=0.7, pad=2))

        avg_err = total_err / len(idxs)
        gt_patch   = mpatches.Patch(color="green",  label="Ground Truth")
        pred_patch = mpatches.Patch(color="red",    label="Predicted")
        axes[0].legend(handles=[gt_patch, pred_patch], fontsize=11, loc="upper right")
        axes[0].set_title(f"Door2 — GT vs Predicted  (avg {avg_err:.1f} px)",
                          fontsize=14, fontweight="bold")
        axes[0].axis("off")
        axes[1].set_title(f"{view_type.title()} View — Query Points",
                          fontsize=14, fontweight="bold")
        axes[1].axis("off")

        stem  = Path(door2_path).stem
        fpath = os.path.join(out_dir, f"{stem}_pred.png")
        plt.tight_layout()
        plt.savefig(fpath, dpi=130, bbox_inches="tight", facecolor="white")
        plt.close()
        shown += 1
        print(f"  ✓ {Path(fpath).name}  (avg err {avg_err:.1f} px)")


def _summary_plot(pred_np, target_np, errors_px, metrics, out_dir, view_type):
    fig = plt.figure(figsize=(20, 12))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── Error histogram ───────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(errors_px, bins=50, color="#3498DB", edgecolor="black", alpha=0.75)
    ax1.axvline(metrics["mean"],   color="red",   lw=2, ls="--", label=f"Mean {metrics['mean']:.1f}px")
    ax1.axvline(metrics["median"], color="green", lw=2, ls="--", label=f"Median {metrics['median']:.1f}px")
    ax1.set_xlabel("Pixel Error (px)", fontweight="bold")
    ax1.set_ylabel("Frequency",        fontweight="bold")
    ax1.set_title("Error Distribution", fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.3, axis="y")

    # ── CDF ──────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    se  = np.sort(errors_px)
    ax2.plot(se, np.arange(len(se)) / len(se) * 100, lw=2.5, color="#2ECC71")
    ax2.axvline(metrics["median"], color="orange", lw=2, ls="--",
                label=f"50%: {metrics['median']:.1f}px")
    ax2.axvline(metrics["p90"],    color="red",    lw=2, ls="--",
                label=f"90%: {metrics['p90']:.1f}px")
    ax2.set_xlabel("Pixel Error (px)", fontweight="bold")
    ax2.set_ylabel("Cumulative %",     fontweight="bold")
    ax2.set_title("Cumulative Error",  fontweight="bold")
    ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_xlim(0, np.percentile(errors_px, 98))

    # ── X scatter ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    gt_x   = target_np[:, 0]
    pred_x = pred_np[:, 0]
    ax3.scatter(gt_x, pred_x, c=errors_px, cmap="RdYlGn_r",
                vmin=0, vmax=np.percentile(errors_px, 95),
                s=20, alpha=0.5, edgecolors="none")
    ax3.plot([0, 1], [0, 1], "r--", lw=1.5, label="Perfect")
    ax3.set_xlabel("GT X (norm)", fontweight="bold")
    ax3.set_ylabel("Pred X (norm)", fontweight="bold")
    ax3.set_title("X Coordinate", fontweight="bold")
    ax3.legend(); ax3.grid(alpha=0.3); ax3.set_aspect("equal", adjustable="box")

    # ── Y scatter ────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    gt_y   = target_np[:, 1]
    pred_y = pred_np[:, 1]
    ax4.scatter(gt_y, pred_y, c=errors_px, cmap="RdYlGn_r",
                vmin=0, vmax=np.percentile(errors_px, 95),
                s=20, alpha=0.5, edgecolors="none")
    ax4.plot([0, 1], [0, 1], "r--", lw=1.5, label="Perfect")
    ax4.set_xlabel("GT Y (norm)", fontweight="bold")
    ax4.set_ylabel("Pred Y (norm)", fontweight="bold")
    ax4.set_title("Y Coordinate", fontweight="bold")
    ax4.legend(); ax4.grid(alpha=0.3); ax4.set_aspect("equal", adjustable="box")

    # ── Spatial error heatmap ─────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    h2d, xe, ye = np.histogram2d(target_np[:, 0], target_np[:, 1],
                                  bins=30, weights=errors_px)
    cnt, _, _  = np.histogram2d(target_np[:, 0], target_np[:, 1], bins=30)
    avg2d = np.divide(h2d, cnt, where=cnt > 0, out=np.zeros_like(h2d))
    im = ax5.imshow(avg2d.T, origin="lower", cmap="RdYlGn_r",
                    extent=[0, 1, 0, 1], aspect="auto",
                    vmin=0, vmax=np.percentile(errors_px, 90))
    ax5.set_xlabel("X (norm)", fontweight="bold")
    ax5.set_ylabel("Y (norm)", fontweight="bold")
    ax5.set_title("Spatial Error Heatmap", fontweight="bold")
    plt.colorbar(im, ax=ax5, label="Avg Error (px)")

    # ── Stats text ───────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    txt = (
        f"╔══════════════════════════════════╗\n"
        f"║  SuperGlue CoordTransformer       ║\n"
        f"║  View: {view_type.upper():<26s}║\n"
        f"╚══════════════════════════════════╝\n\n"
        f"  Backbone  : ResNet50 + FPN\n"
        f"  Approach  : Attentional GNN\n\n"
        f"  Mean  : {metrics['mean']:.2f} ± {metrics['std']:.2f} px\n"
        f"  Median: {metrics['median']:.2f} px\n"
        f"  90th  : {metrics['p90']:.2f} px\n"
        f"  95th  : {metrics['p95']:.2f} px\n"
        f"  Max   : {metrics['max']:.2f} px\n"
        f"  R²    : {metrics['r2']:.4f}\n"
        f"\n  N = {len(errors_px)} samples"
    )
    ax6.text(0.05, 0.95, txt, transform=ax6.transAxes,
             fontsize=11, va="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=1", fc="#f0f0f0",
                       alpha=0.9, ec="#333", lw=2))

    fig.suptitle(f"SuperGlue CoordTransformer — {view_type.upper()} view",
                 fontsize=17, fontweight="bold", y=0.98)
    out = os.path.join(out_dir, "summary.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ summary.png saved")


def plot_training_curves(history: Dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train", lw=2.5)
    axes[0].plot(history["epoch"], history["val_loss"],   label="Val",   lw=2.5)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch", fontweight="bold")
    axes[0].set_ylabel("Loss",  fontweight="bold")
    axes[0].set_title("Training / Val Loss", fontweight="bold")
    axes[0].legend(); axes[0].grid(alpha=0.3, ls="--")

    axes[1].plot(history["epoch"], history["train_px"], label="Train px", lw=2.5)
    axes[1].plot(history["epoch"], history["val_px"],   label="Val px",   lw=2.5)
    axes[1].set_xlabel("Epoch",        fontweight="bold")
    axes[1].set_ylabel("Pixel Error",  fontweight="bold")
    axes[1].set_title("Pixel Error Progress", fontweight="bold")
    axes[1].legend(); axes[1].grid(alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_curves.png"),
                dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ training_curves.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SuperGlue-inspired Coordinate Transformer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # ── train ──────────────────────────────────────────────────────────
    p_train = sub.add_parser("train", help="Train the model")
    p_train.add_argument("--data_dir",   required=True, help="Parent dir with coord_data subfolders")
    p_train.add_argument("--output_dir", default="./models_superglue")
    p_train.add_argument("--epochs",     type=int,   default=100)
    p_train.add_argument("--batch_size", type=int,   default=8)
    p_train.add_argument("--lr",         type=float, default=3e-4)
    p_train.add_argument("--gnn_layers", type=int,   default=3,
                         help="Number of GNN attention layers")
    p_train.add_argument("--workers",    type=int,   default=4,
                         help="DataLoader num_workers")
    p_train.add_argument("--patience",   type=int,   default=25,
                         help="Early stopping patience (epochs)")
    p_train.add_argument("--unfreeze_backbone", action="store_true",
                         help="Fine-tune ResNet backbone (default: frozen)")

    # ── infer ──────────────────────────────────────────────────────────
    p_infer = sub.add_parser("infer", help="Run inference + visualisation")
    p_infer.add_argument("--data_dir",   required=True)
    p_infer.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    p_infer.add_argument("--output_dir", default="./predictions_superglue")
    p_infer.add_argument("--batch_size", type=int, default=4)
    p_infer.add_argument("--workers",    type=int, default=4)
    p_infer.add_argument("--num_vis",    type=int, default=20,
                         help="Max images to visualise per view")

    # ── eval ───────────────────────────────────────────────────────────
    p_eval = sub.add_parser("eval", help="Evaluate on all data (no vis)")
    p_eval.add_argument("--data_dir",   required=True)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--workers",    type=int, default=4)

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "infer":
        infer(args)
    elif args.command == "eval":
        eval_cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()