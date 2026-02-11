#!/usr/bin/env python3
"""
=============================================================================
SuperGlue Coord Transformer — Inference + Visualization Tool
=============================================================================
Two modes:

  1. GT mode   — run on samples that HAVE ground truth labels, plot pred vs GT
  2. Custom mode — pick arbitrary (x,y) pixel points in any view image,
                   predict where they land in door2

Usage examples
--------------
# Mode 1: GT comparison on first 10 top-view samples
python infer_visualize.py gt \
    --data_dir /path/to/coord_data \
    --checkpoint ./models_superglue/best_model.pth \
    --view_type top \
    --num_images 10 \
    --output_dir ./vis_gt

# Mode 2: Custom points (x y pairs, space-separated)
python infer_visualize.py custom \
    --door2_img  /path/to/door2/frame_001.jpg \
    --view_img   /path/to/top/frame_001.jpg \
    --checkpoint ./models_superglue/best_model.pth \
    --points "320 240" "640 480" "960 200" \
    --output_dir ./vis_custom

# Mode 2: Interactive — click points on the view image
python infer_visualize.py custom \
    --door2_img  /path/to/door2/frame_001.jpg \
    --view_img   /path/to/top/frame_001.jpg \
    --checkpoint ./models_superglue/best_model.pth \
    --interactive \
    --output_dir ./vis_custom
=============================================================================
"""

import os
import sys
import json
import math
import argparse
import warnings
from pathlib import Path
from typing import List, Dict, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import FeaturePyramidNetwork


# ─────────────────────────────────────────────────────────────────────────────
# COPY of model classes from superglue_coord_transformer.py
# (keep this file self-contained so you don't need to import the training script)
# ─────────────────────────────────────────────────────────────────────────────

IMG_H, IMG_W   = 360, 640
IMAGENET_MEAN  = [0.485, 0.456, 0.406]
IMAGENET_STD   = [0.229, 0.224, 0.225]

TRANSFORM_VAL = T.Compose([
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResNetFPN(nn.Module):
    def __init__(self, out_channels=256, pretrained=True, freeze=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[512, 1024, 2048], out_channels=out_channels)
        if freeze:
            for name, p in self.named_parameters():
                if not name.startswith("fpn."):
                    p.requires_grad = False

    def forward(self, x):
        x  = self.layer0(x)
        x  = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return self.fpn({"c3": c3, "c4": c4, "c5": c5})


def sample_features(feat_map, pts_norm):
    grid    = pts_norm * 2 - 1
    grid    = grid[:, None, None, :]
    sampled = F.grid_sample(feat_map, grid, mode="bilinear",
                            padding_mode="border", align_corners=True)
    return sampled[:, :, 0, 0]


def get_position_grid(H, W, device):
    ys = torch.linspace(0, 1, H, device=device)
    xs = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], dim=-1)


class PositionEncoder(nn.Module):
    def __init__(self, out_dim, num_freqs=8):
        super().__init__()
        freqs = 2 ** torch.arange(num_freqs).float() * math.pi
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(4 * num_freqs, out_dim)

    def forward(self, xy):
        x   = xy[..., :1]
        y   = xy[..., 1:]
        enc = torch.cat([torch.sin(x * self.freqs), torch.cos(x * self.freqs),
                         torch.sin(y * self.freqs), torch.cos(y * self.freqs)], dim=-1)
        return self.proj(enc)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn   = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(self, q, kv):
        q, kv   = self.norm_q(q), self.norm_kv(kv)
        out, _  = self.attn(q, kv, kv)
        return out


class AttentionalGNN(nn.Module):
    def __init__(self, dim, num_layers=3, num_heads=4):
        super().__init__()
        self.self_attn_layers  = nn.ModuleList([MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)])
        self.cross_attn_layers = nn.ModuleList([MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)])
        self.ffn_layers   = nn.ModuleList([nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim)) for _ in range(num_layers)])
        self.query_ffn    = nn.ModuleList([nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim)) for _ in range(num_layers)])
        self.query_cross  = nn.ModuleList([MultiHeadCrossAttention(dim, num_heads) for _ in range(num_layers)])

    def forward(self, query, tokens):
        for sa, ca, ffn, qcross, qffn in zip(
                self.self_attn_layers, self.cross_attn_layers,
                self.ffn_layers, self.query_cross, self.query_ffn):
            tokens = tokens + sa(tokens, tokens)
            tokens = tokens + ffn(tokens)
            query  = query  + qcross(query, tokens)
            query  = query  + qffn(query)
            tokens = tokens + ca(tokens, query)
        return query, tokens


class CoordTransformerNet(nn.Module):
    def __init__(self, fpn_channels=256, gnn_dim=256, gnn_layers=3,
                 num_heads=4, use_level="c4", freeze_backbone=True):
        super().__init__()
        self.use_level = use_level
        self.backbone  = ResNetFPN(out_channels=fpn_channels, pretrained=True, freeze=freeze_backbone)
        self.query_fuse = nn.Sequential(nn.Linear(fpn_channels*3, gnn_dim), nn.LayerNorm(gnn_dim), nn.GELU())
        self.pos_enc    = PositionEncoder(gnn_dim, num_freqs=8)
        self.token_proj = nn.Sequential(nn.Linear(fpn_channels, gnn_dim), nn.LayerNorm(gnn_dim))
        self.gnn        = AttentionalGNN(gnn_dim, num_layers=gnn_layers, num_heads=num_heads)
        self.score_head = nn.Sequential(nn.Linear(gnn_dim, gnn_dim//2), nn.GELU(), nn.Linear(gnn_dim//2, 1))

    def encode(self, img):
        return self.backbone(img)

    def forward(self, door2_img, view_img, view_pt):
        B      = door2_img.shape[0]
        device = door2_img.device

        door2_feats = self.encode(door2_img)
        view_feats  = self.encode(view_img)

        desc_parts = [sample_features(view_feats[l], view_pt) for l in ("c3","c4","c5")]
        view_desc  = self.query_fuse(torch.cat(desc_parts, dim=-1))
        view_desc  = view_desc + self.pos_enc(view_pt)
        query      = view_desc.unsqueeze(1)

        door2_feat_map = door2_feats[self.use_level]
        Hf, Wf   = door2_feat_map.shape[2:]
        tokens   = self.token_proj(door2_feat_map.flatten(2).permute(0,2,1))
        pos_grid = get_position_grid(Hf, Wf, device)
        tokens   = tokens + self.pos_enc(pos_grid.unsqueeze(0).expand(B,-1,-1))

        query, tokens = self.gnn(query, tokens)
        scores   = self.score_head(tokens).squeeze(-1)
        weights  = torch.softmax(scores, dim=-1)
        pred_pt  = (weights.unsqueeze(-1) * pos_grid.unsqueeze(0).expand(B,-1,-1)).sum(dim=1)
        return pred_pt


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> CoordTransformerNet:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg  = ckpt.get("config", {
        "fpn_channels": 256, "gnn_dim": 256,
        "gnn_layers": 3, "num_heads": 4, "use_level": "c4"
    })
    model = CoordTransformerNet(**cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"  ✓ Loaded checkpoint (epoch {ckpt.get('epoch','?')}, "
          f"val_px={ckpt.get('val_px', ckpt.get('val_loss','?'))})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def predict_points(model, door2_img_path, view_img_path,
                   view_pts_px: List[Tuple[float,float]], device):
    """
    Predict door2 pixel coords for a list of view pixel coords.
    Returns list of (pred_x_px, pred_y_px).
    """
    with Image.open(door2_img_path) as im: d_w, d_h = im.size
    with Image.open(view_img_path)  as im: v_w, v_h = im.size

    door2_t = TRANSFORM_VAL(Image.open(door2_img_path).convert("RGB")).unsqueeze(0).to(device)
    view_t  = TRANSFORM_VAL(Image.open(view_img_path).convert("RGB")).unsqueeze(0).to(device)

    results = []
    for vx, vy in view_pts_px:
        vpt = torch.tensor([[vx / v_w, vy / v_h]], dtype=torch.float32, device=device)
        with torch.no_grad():
            pred = model(door2_t, view_t, vpt)
        results.append((pred[0,0].item() * d_w, pred[0,1].item() * d_h))
    return results, (d_w, d_h), (v_w, v_h)


# ─────────────────────────────────────────────────────────────────────────────
# DATA HELPERS (minimal copy)
# ─────────────────────────────────────────────────────────────────────────────

def collect_samples_for_viz(parent_dir: str, view_type: str) -> List[Dict]:
    parent = Path(parent_dir)
    samples = []
    for folder in sorted(parent.iterdir()):
        if not folder.is_dir(): continue
        coord_file = folder / f"coords_{view_type}.json"
        if not coord_file.exists(): continue
        try:
            entries = json.loads(coord_file.read_text())
        except Exception:
            continue
        for entry in entries:
            def parse(p):
                parts = p.replace("\\","/").split("/")
                return parts[-2], parts[-1]
            f1, fn1 = parse(entry["file1_path"])
            f2, fn2 = parse(entry["file2_path"])
            if f1 != "door2" or f2 != view_type: continue
            d_path = str(folder / f1 / fn1)
            v_path = str(folder / f2 / fn2)
            if not (os.path.exists(d_path) and os.path.exists(v_path)): continue
            c1 = {c["number"]: c for c in entry["image1_coordinates"]}
            c2 = {c["number"]: c for c in entry["image2_coordinates"]}
            for num, p1 in c1.items():
                p2 = c2.get(num)
                if p2 is None: continue
                samples.append({
                    "door2_path": d_path, "view_path": v_path,
                    "door2_pt": [float(p1["x"]), float(p1["y"])],
                    "view_pt":  [float(p2["x"]), float(p2["y"])],
                    "point_num": num,
                })
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# COLOR PALETTE — distinct colors per point index
# ─────────────────────────────────────────────────────────────────────────────

POINT_COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#34495E", "#FF6B9D", "#00BCD4",
]

def pt_color(i): return POINT_COLORS[i % len(POINT_COLORS)]


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1 — GT COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def run_gt_mode(args):
    device = get_device()
    print(f"\n{'='*65}")
    print("GT Comparison Mode")
    print(f"{'='*65}")
    print(f"  Device    : {device}")
    print(f"  View type : {args.view_type}")

    model   = load_model(args.checkpoint, device)
    samples = collect_samples_for_viz(args.data_dir, args.view_type)
    print(f"  Samples   : {len(samples)}")
    if not samples:
        print("ERROR: no samples found."); sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Group by (door2, view) image pair so we plot all points together
    groups: Dict[Tuple[str,str], List] = {}
    for s in samples:
        key = (s["door2_path"], s["view_path"])
        groups.setdefault(key, []).append(s)

    all_errors = []
    n_plotted  = 0

    for (d_path, v_path), pts in list(groups.items()):
        if args.num_images and n_plotted >= args.num_images:
            break

        # ── predict all points for this pair ──────────────────────────
        view_pts_px = [(s["view_pt"][0],  s["view_pt"][1])  for s in pts]
        gt_pts_px   = [(s["door2_pt"][0], s["door2_pt"][1]) for s in pts]

        preds_px, (d_w, d_h), (v_w, v_h) = predict_points(
            model, d_path, v_path, view_pts_px, device)

        errors = [
            math.hypot(px - gx, py - gy)
            for (px,py),(gx,gy) in zip(preds_px, gt_pts_px)
        ]
        all_errors.extend(errors)

        # ── load images ───────────────────────────────────────────────
        door2_arr = np.array(Image.open(d_path).convert("RGB"))
        view_arr  = np.array(Image.open(v_path).convert("RGB"))

        # ── figure: left = door2, right = view ────────────────────────
        fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(24, 11),
                                          gridspec_kw={"wspace": 0.04})
        ax_d.imshow(door2_arr); ax_d.axis("off")
        ax_v.imshow(view_arr);  ax_v.axis("off")

        for i, (s, (px,py), (gx,gy), err) in enumerate(
                zip(pts, preds_px, gt_pts_px, errors)):
            c   = pt_color(i)
            num = s["point_num"]

            # Door2: GT circle (filled), Pred X, connecting arrow
            ax_d.plot(gx, gy, "o", ms=14, color=c, mec="white", mew=2, zorder=5)
            ax_d.plot(px, py, "x", ms=14, color=c, mew=3.5,     zorder=6)
            ax_d.annotate("",
                xy=(px, py), xytext=(gx, gy),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=2, alpha=0.85),
                zorder=4)
            # label
            ax_d.text(gx + 12, gy - 12,
                      f"#{num}  {err:.0f}px",
                      fontsize=9, color="white", fontweight="bold",
                      bbox=dict(fc=c, alpha=0.85, pad=2, boxstyle="round,pad=0.3"),
                      zorder=7)

            # View: query point
            vx, vy = s["view_pt"]
            ax_v.plot(vx, vy, "o", ms=14, color=c, mec="white", mew=2, zorder=5)
            ax_v.text(vx + 12, vy - 12, f"#{num}",
                      fontsize=9, color="white", fontweight="bold",
                      bbox=dict(fc=c, alpha=0.85, pad=2, boxstyle="round,pad=0.3"),
                      zorder=6)

        avg_err = np.mean(errors)
        legend_items = [
            mpatches.Patch(color="none", label="● GT point"),
            mpatches.Patch(color="none", label="✕ Prediction"),
            mpatches.Patch(color="none", label=f"avg err: {avg_err:.1f} px"),
        ]
        ax_d.legend(handles=legend_items, loc="lower right", fontsize=11,
                    facecolor="#222", labelcolor="white", edgecolor="gray",
                    framealpha=0.85)
        ax_d.set_title(f"Door2 — GT (●) vs Predicted (✕)   avg={avg_err:.1f} px",
                        fontsize=14, fontweight="bold", pad=10)
        ax_v.set_title(f"{args.view_type.title()} View — Query Points",
                        fontsize=14, fontweight="bold", pad=10)

        stem   = Path(d_path).stem
        out_fp = os.path.join(args.output_dir, f"gt_{stem}.png")
        plt.savefig(out_fp, dpi=140, bbox_inches="tight", facecolor="#111")
        plt.close()
        print(f"  ✓ {Path(out_fp).name}   ({len(pts)} pts, avg={avg_err:.1f}px)")
        n_plotted += 1

    if all_errors:
        print(f"\n  Overall  mean={np.mean(all_errors):.1f}  "
              f"median={np.median(all_errors):.1f}  "
              f"90th={np.percentile(all_errors,90):.1f} px  "
              f"(N={len(all_errors)})")

    print(f"\n✓ Saved {n_plotted} images → {args.output_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2 — CUSTOM POINTS (or interactive click)
# ─────────────────────────────────────────────────────────────────────────────

def _collect_clicks(view_img_path: str, n_max: int = 20) -> List[Tuple[float,float]]:
    """Open a matplotlib window; user clicks points, press Enter when done."""
    img   = np.array(Image.open(view_img_path).convert("RGB"))
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"Click up to {n_max} points on the VIEW image.  "
                 "Press ENTER when done, ESC to cancel.",
                 fontsize=13, fontweight="bold")

    clicked = []

    def on_click(event):
        if event.inaxes != ax: return
        if len(clicked) >= n_max: return
        x, y = event.xdata, event.ydata
        clicked.append((x, y))
        c = pt_color(len(clicked)-1)
        ax.plot(x, y, "o", ms=12, color=c, mec="white", mew=2)
        ax.text(x+10, y-10, str(len(clicked)), fontsize=10,
                color="white", fontweight="bold",
                bbox=dict(fc=c, alpha=0.85, pad=2, boxstyle="round"))
        fig.canvas.draw()

    def on_key(event):
        if event.key in ("enter", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event",    on_key)
    plt.tight_layout()
    plt.show()
    return clicked


def run_custom_mode(args):
    device = get_device()
    print(f"\n{'='*65}")
    print("Custom Points Mode")
    print(f"{'='*65}")
    print(f"  Device   : {device}")
    print(f"  Door2    : {args.door2_img}")
    print(f"  View     : {args.view_img}")

    model = load_model(args.checkpoint, device)
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Collect points ────────────────────────────────────────────────
    if args.interactive:
        print("\n  Opening interactive window — click on the VIEW image...")
        view_pts = _collect_clicks(args.view_img, n_max=20)
        if not view_pts:
            print("  No points selected. Exiting.")
            return
        print(f"  {len(view_pts)} point(s) collected.")
    else:
        if not args.points:
            print("ERROR: provide --points \"x y\" ... or use --interactive")
            sys.exit(1)
        view_pts = []
        for p in args.points:
            parts = p.strip().split()
            if len(parts) != 2:
                print(f"  [WARN] skipping bad point: {p!r}"); continue
            view_pts.append((float(parts[0]), float(parts[1])))

    print(f"\n  Running inference on {len(view_pts)} point(s)...")
    preds_px, (d_w, d_h), (v_w, v_h) = predict_points(
        model, args.door2_img, args.view_img, view_pts, device)

    for i, ((vx,vy),(px,py)) in enumerate(zip(view_pts, preds_px)):
        print(f"    Point #{i+1}: view=({vx:.0f},{vy:.0f})  →  "
              f"door2=({px:.0f},{py:.0f})")

    # ── Plot ──────────────────────────────────────────────────────────
    door2_arr = np.array(Image.open(args.door2_img).convert("RGB"))
    view_arr  = np.array(Image.open(args.view_img).convert("RGB"))

    fig, (ax_v, ax_d) = plt.subplots(1, 2, figsize=(26, 12),
                                      gridspec_kw={"wspace": 0.04})
    ax_v.imshow(view_arr);  ax_v.axis("off")
    ax_d.imshow(door2_arr); ax_d.axis("off")

    for i, ((vx,vy),(px,py)) in enumerate(zip(view_pts, preds_px)):
        c = pt_color(i)

        # View: input query point
        ax_v.plot(vx, vy, "o", ms=15, color=c, mec="white", mew=2.5, zorder=5)
        ax_v.text(vx+12, vy-12, f"#{i+1}",
                  fontsize=11, color="white", fontweight="bold",
                  bbox=dict(fc=c, alpha=0.9, pad=3, boxstyle="round,pad=0.3"),
                  zorder=6)

        # Door2: predicted location — star marker
        ax_d.plot(px, py, "*", ms=22, color=c, mec="white", mew=1.5, zorder=5)
        ax_d.text(px+14, py-14, f"#{i+1}  ({px:.0f},{py:.0f})",
                  fontsize=10, color="white", fontweight="bold",
                  bbox=dict(fc=c, alpha=0.9, pad=3, boxstyle="round,pad=0.3"),
                  zorder=6)

    # Arrows connecting numbered points across figures (can't draw across subplots,
    # so we draw a visual index strip instead)
    ax_v.set_title("View Image — Query Points (input)",
                   fontsize=15, fontweight="bold", pad=10, color="white")
    ax_d.set_title("Door2 Image — Predicted Locations (★)",
                   fontsize=15, fontweight="bold", pad=10, color="white")

    fig.patch.set_facecolor("#111")
    ax_v.set_facecolor("#111")
    ax_d.set_facecolor("#111")

    # Legend strip at the bottom
    legend_items = [
        mpatches.Patch(color=pt_color(i), label=f"Point #{i+1}  "
                       f"view=({view_pts[i][0]:.0f},{view_pts[i][1]:.0f})  "
                       f"→  door2=({preds_px[i][0]:.0f},{preds_px[i][1]:.0f})")
        for i in range(len(view_pts))
    ]
    fig.legend(handles=legend_items, loc="lower center",
               ncol=min(4, len(view_pts)),
               fontsize=11, facecolor="#222", labelcolor="white",
               edgecolor="gray", framealpha=0.9,
               bbox_to_anchor=(0.5, 0.01))

    fig.suptitle("SuperGlue CoordTransformer — Custom Point Inference",
                 fontsize=17, fontweight="bold", color="white", y=0.99)

    stem = Path(args.view_img).stem
    out  = os.path.join(args.output_dir, f"custom_{stem}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#111")
    plt.close()
    print(f"\n✓ Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SuperGlue Coord Transformer — Inference Visualizer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # ── GT mode ────────────────────────────────────────────────────────
    p_gt = sub.add_parser("gt", help="GT comparison (pred vs ground truth)")
    p_gt.add_argument("--data_dir",   required=True, help="Parent coord_data dir")
    p_gt.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    p_gt.add_argument("--view_type",  default="top", choices=["top","bottom"])
    p_gt.add_argument("--num_images", type=int, default=10,
                      help="Max image pairs to visualise (0 = all)")
    p_gt.add_argument("--output_dir", default="./vis_gt")

    # ── Custom mode ────────────────────────────────────────────────────
    p_c = sub.add_parser("custom", help="Predict arbitrary view points → door2")
    p_c.add_argument("--door2_img",   required=True, help="Path to door2 image")
    p_c.add_argument("--view_img",    required=True, help="Path to view image")
    p_c.add_argument("--checkpoint",  required=True, help="Path to best_model.pth")
    p_c.add_argument("--points",      nargs="*", default=[],
                     metavar="'X Y'",
                     help='View pixel coords, e.g. --points "320 240" "960 540"')
    p_c.add_argument("--interactive", action="store_true",
                     help="Open GUI to click points on the view image")
    p_c.add_argument("--output_dir",  default="./vis_custom")

    args = parser.parse_args()

    if args.command == "gt":
        run_gt_mode(args)
    elif args.command == "custom":
        run_custom_mode(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()