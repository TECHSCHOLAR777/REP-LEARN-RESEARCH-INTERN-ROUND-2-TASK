#!/usr/bin/env python3
"""
evaluate_mae.py — MAE Encoder Evaluation Pipeline
Target Hardware: NVIDIA A100-SXM4-40GB | AMD EPYC 7742 | 1TB RAM

Evaluates a pretrained MAE encoder checkpoint with:
  - Linear probe classifier  (train / val / test accuracy)
  - KNN classifier           (k=5, k=10)
  - Silhouette score         (cosine, L2-normalised)
  - t-SNE visualisation
  - UMAP visualisation
  - Confusion matrix
  - Classification report
  - All metrics saved to metrics.json

Usage:
    python evaluate_mae.py
    python evaluate_mae.py --checkpoint /path/to/best_checkpoint.pth
    python evaluate_mae.py --batch-size 256 --workers 8
    python evaluate_mae.py --no-umap          # skip UMAP if not installed
"""

import os
import sys
import gc
import json
import time
import random
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
    silhouette_samples,
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

class EvalConfig:
    # ── Paths ──────────────────────────────────────────────────────────────
    CHECKPOINT   = "/workspace/projects/mae/checkpoints/best_checkpoint.pth"
    DATASET_ROOT = "/workspace/dataset/ROD-Dataset/dataset"
    OUTPUT_DIR   = "/workspace/projects/mae/evaluation"

    # ── Architecture — must match train_mae.py exactly ─────────────────────
    IMG_SIZE          = 224
    PATCH_SIZE        = 16
    IN_CHANS          = 3
    EMBED_DIM         = 384
    ENCODER_DEPTH     = 12
    ENCODER_HEADS     = 6
    DECODER_EMBED_DIM = 192
    DECODER_DEPTH     = 4
    DECODER_HEADS     = 4
    DROP_PATH_RATE    = 0.1
    MASK_RATIO        = 0.75

    # ── Feature extraction ─────────────────────────────────────────────────
    BATCH_SIZE      = 512     # large batch — extraction only, no grad
    NUM_WORKERS     = 16
    PIN_MEMORY      = True
    PREFETCH_FACTOR = 4

    # ── Representation ─────────────────────────────────────────────────────
    # "cls_gap": CLS vector || GAP of patch tokens  → [B, 2·D = 768]
    # "cls":     CLS vector only                    → [B, D   = 384]
    # "gap":     GAP of patch tokens only           → [B, D   = 384]
    REPR_TYPE = "cls_gap"     # best downstream performance

    # ── Linear probe ───────────────────────────────────────────────────────
    PROBE_MAX_ITER   = 1000
    PROBE_C          = 1.0    # inverse regularisation strength
    PROBE_SOLVER     = "lbfgs"

    # ── KNN ────────────────────────────────────────────────────────────────
    KNN_KS           = [5, 10]

    # ── t-SNE ──────────────────────────────────────────────────────────────
    TSNE_PERPLEXITY  = 40
    TSNE_N_ITER      = 1500
    TSNE_SUBSAMPLE   = 4000   # cap for speed; set None to use all

    # ── UMAP ───────────────────────────────────────────────────────────────
    UMAP_N_NEIGHBORS = 30
    UMAP_MIN_DIST    = 0.1
    UMAP_SUBSAMPLE   = 4000   # cap for speed; set None to use all

    # ── Silhouette ─────────────────────────────────────────────────────────
    SIL_SUBSAMPLE    = 5000   # silhouette is O(n²); cap for speed

    # ── ImageNet normalisation ─────────────────────────────────────────────
    IMAGENET_MEAN    = (0.485, 0.456, 0.406)
    IMAGENET_STD     = (0.229, 0.224, 0.225)

    # ── Hardware ───────────────────────────────────────────────────────────
    USE_BF16 = True
    USE_TF32 = True

    @property
    def feat_dim(self):
        if self.REPR_TYPE == "cls_gap":
            return self.EMBED_DIM * 2
        return self.EMBED_DIM

    @property
    def amp_dtype(self):
        return torch.bfloat16 if self.USE_BF16 else torch.float16


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="MAE Encoder Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint",  type=str, default=None,
                   help="Path to best_checkpoint.pth")
    p.add_argument("--dataset",     type=str, default=None,
                   help="Dataset root path")
    p.add_argument("--output-dir",  type=str, default=None,
                   help="Evaluation output directory")
    p.add_argument("--batch-size",  type=int, default=None)
    p.add_argument("--workers",     type=int, default=None)
    p.add_argument("--repr-type",   type=str, default=None,
                   choices=["cls_gap", "cls", "gap"],
                   help="Which encoder representation to evaluate")
    p.add_argument("--no-umap",     action="store_true",
                   help="Skip UMAP (useful if umap-learn not installed)")
    p.add_argument("--no-bf16",     action="store_true")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def apply_args(cfg: EvalConfig, args) -> EvalConfig:
    if args.checkpoint: cfg.CHECKPOINT   = args.checkpoint
    if args.dataset:    cfg.DATASET_ROOT = args.dataset
    if args.output_dir: cfg.OUTPUT_DIR   = args.output_dir
    if args.batch_size: cfg.BATCH_SIZE   = args.batch_size
    if args.workers:    cfg.NUM_WORKERS  = args.workers
    if args.repr_type:  cfg.REPR_TYPE    = args.repr_type
    if args.no_bf16:    cfg.USE_BF16     = False
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: SETUP UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_logging(log_dir: Path) -> logging.Logger:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"evaluate_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def configure_hardware(cfg: EvalConfig) -> torch.device:
    if cfg.USE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        logging.info(f"GPU : {props.name}  VRAM: {props.total_memory/1e9:.1f} GB")
        logging.info(f"BF16: {torch.cuda.is_bf16_supported()}")
    return device


def create_output_dirs(cfg: EvalConfig) -> dict:
    base = Path(cfg.OUTPUT_DIR)
    dirs = {
        "root":    base,
        "plots":   base / "plots",
        "metrics": base / "metrics",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: DATASET — LABELED
# ─────────────────────────────────────────────────────────────────────────────

class LabeledImageDataset(Dataset):
    """
    Loads images + integer class labels from a YOLO-style directory layout:
        <split>/images/<name>.jpg
        <split>/labels/<name>.txt   (first token on first line = class id)

    Labels are detected automatically. If no labels directory exists,
    all images are assigned class 0 (unlabeled mode for feature extraction).
    """
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(self, img_dir: str, label_dir: str = None, transform=None):
        self.img_dir   = Path(img_dir)
        self.label_dir = Path(label_dir) if label_dir else None
        self.transform = transform

        self.samples = sorted([
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in self.EXTENSIONS
        ])
        if len(self.samples) == 0:
            raise ValueError(f"No images found in: {img_dir}")

    def __len__(self):
        return len(self.samples)

    def _read_label(self, img_path: Path) -> int:
        if self.label_dir is None:
            return 0
        lbl_path = self.label_dir / (img_path.stem + ".txt")
        if not lbl_path.exists() or lbl_path.stat().st_size == 0:
            return -1   # sentinel: no label available
        try:
            with open(lbl_path) as f:
                line = f.readline().strip()
            return int(line.split()[0]) if line else -1
        except Exception:
            return -1

    def __getitem__(self, idx: int):
        path  = self.samples[idx]
        label = self._read_label(path)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logging.warning(f"Skipping corrupt image {path}: {e}")
            return self.__getitem__((idx + 1) % len(self.samples))
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_eval_transform(cfg: EvalConfig) -> T.Compose:
    """Deterministic, no augmentation — same as val_transform in train_mae.py."""
    return T.Compose([
        T.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
    ])


def discover_classes(dataset_root: str) -> dict:
    """
    Scan all label .txt files across train/valid/test to build a
    complete class-id → class-name mapping.
    Falls back to integer string names if no names are found.
    """
    root = Path(dataset_root)
    class_ids = set()
    for split in ["train", "valid", "test"]:
        lbl_dir = root / split / "labels"
        if not lbl_dir.exists():
            continue
        for lbl_file in lbl_dir.glob("*.txt"):
            if lbl_file.stat().st_size == 0:
                continue
            try:
                with open(lbl_file) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            class_ids.add(int(line.split()[0]))
            except Exception:
                continue

    # Try data.yaml for human-readable names
    names_map = {}
    yaml_path = root / "data.yaml"
    if yaml_path.exists():
        try:
            # Minimal YAML parser — avoids pyyaml dependency
            with open(yaml_path) as f:
                in_names = False
                idx      = 0
                for line in f:
                    line = line.rstrip()
                    if line.strip().startswith("names:"):
                        in_names = True
                        continue
                    if in_names:
                        stripped = line.strip().lstrip("-").strip()
                        if stripped and not stripped.startswith("#"):
                            # Stop if we hit another top-level key
                            if not line.startswith(" ") and not line.startswith("\t") \
                               and not line.startswith("-"):
                                break
                            names_map[idx] = stripped
                            idx += 1
                        elif stripped == "":
                            continue
        except Exception:
            pass

    if not class_ids:
        logging.warning("No label files found — using class_id=0 for all samples")
        class_ids = {0}

    n = max(class_ids) + 1
    id_to_name = {i: names_map.get(i, f"class_{i}") for i in range(n)}
    logging.info(f"Detected {n} classes: {id_to_name}")
    return id_to_name


def build_split_loader(split: str, cfg: EvalConfig) -> DataLoader:
    root    = Path(cfg.DATASET_ROOT)
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"

    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    lbl_dir_arg = str(lbl_dir) if lbl_dir.exists() else None

    ds = LabeledImageDataset(
        img_dir   = str(img_dir),
        label_dir = lbl_dir_arg,
        transform = build_eval_transform(cfg),
    )
    loader = DataLoader(
        ds,
        batch_size        = cfg.BATCH_SIZE,
        shuffle           = False,
        num_workers       = cfg.NUM_WORKERS,
        pin_memory        = cfg.PIN_MEMORY,
        persistent_workers= True,
        prefetch_factor   = cfg.PREFETCH_FACTOR,
        drop_last         = False,
    )
    logging.info(f"  {split:5s}: {len(ds):6d} images | {len(loader):4d} batches")
    return loader, ds


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: MODEL ARCHITECTURE (verbatim from train_mae.py)
# ─────────────────────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep  = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        noise = torch.rand(shape, dtype=x.dtype, device=x.device)
        noise.floor_().div_(keep)
        return x * noise


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.norm1     = nn.LayerNorm(dim)
        self.attn      = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2     = nn.LayerNorm(dim)
        mlp_hidden     = int(dim * mlp_ratio)
        self.mlp       = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        x  = x + self.drop_path(self.attn(nx, nx, nx, need_weights=False)[0])
        x  = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MaskedAutoencoder(nn.Module):
    """Exact architecture copy from train_mae.py. Do not modify."""

    def __init__(self, cfg):
        super().__init__()
        self.patch_size  = cfg.PATCH_SIZE
        self.mask_ratio  = cfg.MASK_RATIO
        self.num_patches = (cfg.IMG_SIZE // cfg.PATCH_SIZE) ** 2
        embed_dim        = cfg.EMBED_DIM

        self.patch_embed = nn.Conv2d(
            cfg.IN_CHANS, embed_dim,
            kernel_size=cfg.PATCH_SIZE, stride=cfg.PATCH_SIZE,
        )
        self.cls_token   = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed   = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim) * 0.02
        )
        dpr = [x.item() for x in
               torch.linspace(0, cfg.DROP_PATH_RATE, cfg.ENCODER_DEPTH)]
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, cfg.ENCODER_HEADS, drop_path=dpr[i])
            for i in range(cfg.ENCODER_DEPTH)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        dec_dim = cfg.DECODER_EMBED_DIM
        self.decoder_embed     = nn.Linear(embed_dim, dec_dim, bias=True)
        self.mask_token        = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.decoder_pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, dec_dim) * 0.02
        )
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(dec_dim, cfg.DECODER_HEADS)
            for _ in range(cfg.DECODER_DEPTH)
        ])
        self.decoder_norm  = nn.LayerNorm(dec_dim)
        self.decoder_pred  = nn.Linear(
            dec_dim, cfg.PATCH_SIZE ** 2 * cfg.IN_CHANS, bias=True
        )

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns [B, num_patches+1, D] — index 0 is CLS."""
        x   = self.patch_embed(x).flatten(2).transpose(1, 2)
        B   = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        x   = x + self.pos_embed[:, 1:, :]
        x   = torch.cat([cls, x], dim=1)
        for block in self.encoder_blocks:
            x = block(x)
        return self.encoder_norm(x)

    @torch.no_grad()
    def extract_representation(self, x: torch.Tensor, repr_type: str = "cls_gap") -> torch.Tensor:
        """
        repr_type:
            "cls_gap" → CLS || GAP  [B, 2·D]   (best downstream)
            "cls"     → CLS only    [B, D]
            "gap"     → GAP only    [B, D]
        """
        feats   = self.extract_features(x)
        cls_vec = feats[:, 0, :]
        gap_vec = feats[:, 1:, :].mean(dim=1)
        if repr_type == "cls":
            return cls_vec
        if repr_type == "gap":
            return gap_vec
        return torch.cat([cls_vec, gap_vec], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: CHECKPOINT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_encoder(checkpoint_path: str, cfg: EvalConfig,
                 device: torch.device) -> MaskedAutoencoder:
    """
    Load the MAE encoder from a training checkpoint.
    Handles both:
      - Full training checkpoints (dict with 'model_state_dict' and 'ema_state_dict')
      - Raw state dicts (legacy .pth files saved as just state_dict)
    Prefers EMA weights when available — they are smoother and typically
    give better downstream accuracy.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logging.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = MaskedAutoencoder(cfg).to(device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        # Full training checkpoint
        epoch = ckpt.get("epoch", "?")
        logging.info(f"  Checkpoint epoch: {epoch}")

        # Prefer EMA shadow weights — they give better downstream accuracy
        ema_sd = ckpt.get("ema_state_dict", {})
        shadow = ema_sd.get("shadow", {}) if isinstance(ema_sd, dict) else {}

        if shadow:
            logging.info("  Loading EMA shadow weights (preferred)")
            # Shadow dict has parameter names matching model.named_parameters()
            model_sd = model.state_dict()
            for name, param in model.named_parameters():
                if name in shadow:
                    model_sd[name] = shadow[name].cpu()
            model.load_state_dict(model_sd)
        else:
            logging.info("  Loading raw model weights (no EMA found)")
            model.load_state_dict(ckpt["model_state_dict"])

        # Log config mismatch warnings
        saved_cfg = ckpt.get("config", {})
        for key in ["EMBED_DIM", "ENCODER_DEPTH", "PATCH_SIZE", "IMG_SIZE"]:
            saved_val = saved_cfg.get(key)
            eval_val  = getattr(cfg, key, None)
            if saved_val is not None and saved_val != eval_val:
                logging.warning(
                    f"  Config mismatch — {key}: checkpoint={saved_val}, "
                    f"eval={eval_val}. Evaluation may fail."
                )
    else:
        # Raw state dict (e.g., from torch.save(model.state_dict(), path))
        logging.info("  Loading raw state dict")
        model.load_state_dict(ckpt)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    total = sum(p.numel() for p in model.parameters())
    logging.info(f"  Parameters: {total:,}")
    logging.info(f"  Representation type: {cfg.REPR_TYPE} → dim={cfg.feat_dim}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: BATCH FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(
    model:     MaskedAutoencoder,
    loader:    DataLoader,
    device:    torch.device,
    cfg:       EvalConfig,
    split_name: str,
) -> tuple:
    """
    Extract L2-normalised representations for an entire split.

    Returns:
        feats  — np.float32  [N, feat_dim]   L2-normalised
        labels — np.int64    [N]
        valid_mask — bool    [N]  True where label != -1

    Design:
    - BF16 autocast on A100 for fast matrix ops in transformer blocks
    - non_blocking=True to overlap CPU→GPU transfers with encoder compute
    - Extracts and L2-normalises on GPU before moving to CPU, reducing
      memory bandwidth during accumulation
    """
    model.eval()
    all_feats  = []
    all_labels = []
    t0         = time.perf_counter()

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=f"Extracting [{split_name}]",
                                 dynamic_ncols=True, unit="batch"):
            imgs = imgs.to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=cfg.amp_dtype):
                feats = model.extract_representation(imgs, repr_type=cfg.REPR_TYPE)

            # L2-normalise on GPU before moving to CPU
            feats = F.normalize(feats, p=2, dim=1)
            all_feats.append(feats.cpu().float().numpy())
            all_labels.append(labels.numpy())

    feats_np  = np.concatenate(all_feats,  axis=0)
    labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)
    elapsed   = time.perf_counter() - t0

    n_total   = len(labels_np)
    n_labeled = int((labels_np >= 0).sum())
    logging.info(
        f"  [{split_name}] {n_total} samples | {n_labeled} labeled | "
        f"{elapsed:.1f}s | {n_total/elapsed:.0f} img/s"
    )
    return feats_np, labels_np


def filter_labeled(feats: np.ndarray, labels: np.ndarray):
    """Remove samples with label=-1 (no label file found)."""
    mask = labels >= 0
    if mask.sum() < len(labels):
        logging.warning(
            f"  Dropping {(~mask).sum()} unlabeled samples (no .txt label file)"
        )
    return feats[mask], labels[mask]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: LINEAR PROBE
# ─────────────────────────────────────────────────────────────────────────────

def run_linear_probe(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    class_names: list,
    cfg: EvalConfig,
) -> dict:
    """
    Fits a multi-class logistic regression (linear probe) on training features.
    Uses L-BFGS solver with warm restarts.
    Features are already L2-normalised (from extract_features).
    """
    logging.info("Training linear probe…")
    t0 = time.perf_counter()

    probe = LogisticRegression(
        C          = cfg.PROBE_C,
        max_iter   = cfg.PROBE_MAX_ITER,
        solver     = cfg.PROBE_SOLVER,
        n_jobs     = -1,
        random_state=42,
        verbose    = 0,
    )
    probe.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    logging.info(f"  Probe fit in {elapsed:.1f}s")

    results = {}
    for split_name, X, y in [("train", X_train, y_train),
                               ("val",   X_val,   y_val),
                               ("test",  X_test,  y_test)]:
        preds = probe.predict(X)
        acc   = accuracy_score(y, preds) * 100
        results[f"{split_name}_accuracy"]   = round(acc, 4)
        results[f"{split_name}_predictions"]= preds.tolist()
        logging.info(f"  Linear probe {split_name} accuracy: {acc:.2f}%")

    # Full classification report on test set
    test_preds  = probe.predict(X_test)
    report_dict = classification_report(
        y_test, test_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_str  = classification_report(
        y_test, test_preds,
        target_names=class_names,
        zero_division=0,
    )
    results["classification_report"]      = report_dict
    results["classification_report_text"] = report_str
    results["test_labels"]                = y_test.tolist()

    logging.info(f"\n{report_str}")
    return results, probe


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: KNN EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def run_knn(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    ks: list,
) -> dict:
    """
    KNN classifier using cosine similarity (features are L2-normalised,
    so cosine similarity = dot product = Euclidean on unit sphere).
    """
    results = {}
    for k in ks:
        logging.info(f"Running KNN (k={k})…")
        knn = KNeighborsClassifier(
            n_neighbors = k,
            metric      = "cosine",
            n_jobs      = -1,
            algorithm   = "brute",   # exact cosine requires brute-force
        )
        knn.fit(X_train, y_train)

        for split_name, X, y in [("val", X_val, y_val),
                                   ("test", X_test, y_test)]:
            preds = knn.predict(X)
            acc   = accuracy_score(y, preds) * 100
            key   = f"knn_k{k}_{split_name}_accuracy"
            results[key] = round(acc, 4)
            logging.info(f"  KNN k={k} {split_name} accuracy: {acc:.2f}%")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: SILHOUETTE SCORE
# ─────────────────────────────────────────────────────────────────────────────

def run_silhouette(
    X: np.ndarray, y: np.ndarray, cfg: EvalConfig
) -> dict:
    """
    Silhouette score with cosine metric on L2-normalised features.
    Subsampled for speed (O(n²) algorithm).
    """
    logging.info("Computing silhouette score…")
    n = len(X)

    if cfg.SIL_SUBSAMPLE and n > cfg.SIL_SUBSAMPLE:
        rng   = np.random.default_rng(42)
        idx   = rng.choice(n, size=cfg.SIL_SUBSAMPLE, replace=False)
        Xs, ys = X[idx], y[idx]
        logging.info(f"  Subsampled {n} → {cfg.SIL_SUBSAMPLE} for silhouette")
    else:
        Xs, ys = X, y

    t0     = time.perf_counter()
    global_sil = silhouette_score(Xs, ys, metric="cosine")
    per_sample = silhouette_samples(Xs, ys, metric="cosine")
    elapsed = time.perf_counter() - t0

    classes     = sorted(np.unique(ys).tolist())
    per_class   = {
        int(c): round(float(per_sample[ys == c].mean()), 6)
        for c in classes
    }
    results = {
        "silhouette_global":   round(float(global_sil), 6),
        "silhouette_per_class": per_class,
        "silhouette_n_samples": int(len(Xs)),
    }
    logging.info(
        f"  Silhouette (cosine, n={len(Xs)}): {global_sil:.4f} [{elapsed:.1f}s]"
    )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11: VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette — up to 30 classes, visually distinct
_PALETTE_30 = [
    "#e6194b","#3cb44b","#ffe119","#4363d8","#f58231","#911eb4","#42d4f4",
    "#f032e6","#bfef45","#fabed4","#469990","#dcbeff","#9A6324","#fffac8",
    "#800000","#aaffc3","#808000","#ffd8b1","#000075","#a9a9a9","#ffffff",
    "#000000","#e6beff","#ffa8a8","#c8ffbe","#ffffd8","#ffc8d2","#d4e6f1",
    "#f9e4b7","#d1f2eb",
]

def _class_colors(n_classes: int) -> list:
    if n_classes <= len(_PALETTE_30):
        return _PALETTE_30[:n_classes]
    # Fall back to matplotlib tab20 cycling
    cmap = plt.cm.get_cmap("tab20", n_classes)
    return [matplotlib.colors.to_hex(cmap(i)) for i in range(n_classes)]


def _scatter_2d(ax, coords, labels, class_names, title, alpha=0.6, s=8):
    classes  = sorted(np.unique(labels).tolist())
    colors   = _class_colors(len(classes))
    for i, c in enumerate(classes):
        mask = labels == c
        name = class_names[c] if c < len(class_names) else f"class_{c}"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   color=colors[i], label=name, alpha=alpha, s=s,
                   linewidths=0, rasterized=True)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Dim 1", fontsize=9)
    ax.set_ylabel("Dim 2", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.3)


def save_tsne(
    X: np.ndarray, y: np.ndarray, class_names: list,
    save_path: Path, cfg: EvalConfig,
):
    logging.info("Running t-SNE…")
    n = len(X)
    if cfg.TSNE_SUBSAMPLE and n > cfg.TSNE_SUBSAMPLE:
        rng  = np.random.default_rng(42)
        idx  = rng.choice(n, size=cfg.TSNE_SUBSAMPLE, replace=False)
        Xs, ys = X[idx], y[idx]
        logging.info(f"  t-SNE subsampled {n} → {cfg.TSNE_SUBSAMPLE}")
    else:
        Xs, ys = X, y

    t0    = time.perf_counter()
    tsne  = TSNE(
        n_components = 2,
        perplexity   = cfg.TSNE_PERPLEXITY,
        n_iter       = cfg.TSNE_N_ITER,
        metric       = "cosine",
        random_state = 42,
        n_jobs       = -1,
        init         = "pca",
    )
    coords = tsne.fit_transform(Xs)
    logging.info(f"  t-SNE done in {time.perf_counter()-t0:.1f}s")

    n_classes = len(np.unique(ys))
    fig, ax   = plt.subplots(figsize=(12, 10))
    _scatter_2d(ax, coords, ys, class_names,
                title=f"t-SNE — MAE Encoder Embeddings (n={len(Xs)}, cosine)")
    if n_classes <= 20:
        ax.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left",
                  fontsize=7, markerscale=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"  Saved t-SNE → {save_path}")
    return coords, ys


def save_umap(
    X: np.ndarray, y: np.ndarray, class_names: list,
    save_path: Path, cfg: EvalConfig,
):
    try:
        import umap
    except ImportError:
        logging.warning(
            "umap-learn not installed. Install with: pip install umap-learn\n"
            "Skipping UMAP."
        )
        return None, None

    logging.info("Running UMAP…")
    n = len(X)
    if cfg.UMAP_SUBSAMPLE and n > cfg.UMAP_SUBSAMPLE:
        rng  = np.random.default_rng(42)
        idx  = rng.choice(n, size=cfg.UMAP_SUBSAMPLE, replace=False)
        Xs, ys = X[idx], y[idx]
        logging.info(f"  UMAP subsampled {n} → {cfg.UMAP_SUBSAMPLE}")
    else:
        Xs, ys = X, y

    t0     = time.perf_counter()
    reducer = umap.UMAP(
        n_neighbors  = cfg.UMAP_N_NEIGHBORS,
        min_dist     = cfg.UMAP_MIN_DIST,
        metric       = "cosine",
        random_state = 42,
        n_jobs       = -1,
        low_memory   = False,
        verbose      = False,
    )
    coords = reducer.fit_transform(Xs)
    logging.info(f"  UMAP done in {time.perf_counter()-t0:.1f}s")

    n_classes = len(np.unique(ys))
    fig, ax   = plt.subplots(figsize=(12, 10))
    _scatter_2d(ax, coords, ys, class_names,
                title=f"UMAP — MAE Encoder Embeddings (n={len(Xs)}, cosine)")
    if n_classes <= 20:
        ax.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left",
                  fontsize=7, markerscale=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"  Saved UMAP → {save_path}")
    return coords, ys


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list, save_path: Path,
    title: str = "Confusion Matrix",
):
    cm       = confusion_matrix(y_true, y_pred)
    cm_norm  = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    n        = len(class_names)
    figsize  = (max(10, n * 0.6 + 2), max(8, n * 0.5 + 2))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm, annot=(n <= 30), fmt=".2f",
        cmap="Blues", ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": max(5, 9 - n // 5)},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Ground Truth", fontsize=10)
    ax.tick_params(axis="x", labelrotation=45, labelsize=max(5, 9 - n // 5))
    ax.tick_params(axis="y", labelsize=max(5, 9 - n // 5))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"  Saved confusion matrix → {save_path}")


def save_silhouette_plot(
    X: np.ndarray, y: np.ndarray, global_score: float,
    class_names: list, save_path: Path,
):
    classes    = sorted(np.unique(y).tolist())
    n          = len(X)
    subsample  = min(n, 5000)
    rng        = np.random.default_rng(42)
    idx        = rng.choice(n, size=subsample, replace=False)
    Xs, ys     = X[idx], y[idx]
    per_sample = silhouette_samples(Xs, ys, metric="cosine")

    class_means = [
        per_sample[ys == c].mean() if (ys == c).sum() > 0 else 0
        for c in classes
    ]
    labels_plot = [
        class_names[c] if c < len(class_names) else f"class_{c}"
        for c in classes
    ]
    colors = [("#4c72b0" if v >= 0 else "#c44e52") for v in class_means]

    fig, ax = plt.subplots(figsize=(max(12, len(classes) * 0.55 + 2), 5))
    bars = ax.bar(labels_plot, class_means, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(global_score, color="green", linestyle="--", linewidth=1.4,
               label=f"Global silhouette: {global_score:.4f}")
    ax.set_title("Per-Class Silhouette Score (cosine, L2-normalised features)",
                 fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Class", fontsize=9)
    ax.set_ylabel("Mean Silhouette Score", fontsize=9)
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"  Saved silhouette plot → {save_path}")


def save_accuracy_summary(results: dict, save_path: Path):
    """Bar chart comparing linear probe and KNN accuracies."""
    labels, vals = [], []
    for key in sorted(results.keys()):
        if "accuracy" in key and isinstance(results[key], (int, float)):
            labels.append(key.replace("_", "\n"))
            vals.append(results[key])

    if not labels:
        return

    colors = ["#4c72b0" if "linear" in l else
              "#dd8452" if "knn" in l else "#55a868"
              for l in labels]

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.1), 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    ax.set_ylim(0, min(100, max(vals) * 1.15))
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("MAE Encoder — Downstream Evaluation Accuracy Summary",
                 fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"  Saved accuracy summary → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12: METRICS SERIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def _make_serializable(obj):
    """Recursively convert numpy types to Python natives for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_metrics(metrics: dict, path: Path):
    clean = _make_serializable(metrics)
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    logging.info(f"  Saved metrics → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13: MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = EvalConfig()
    cfg  = apply_args(cfg, args)
    skip_umap = args.no_umap

    set_seed(args.seed)

    # ── Directories ─────────────────────────────────────────────────────────
    dirs = create_output_dirs(cfg)

    # ── Logging ─────────────────────────────────────────────────────────────
    setup_logging(dirs["root"])
    logging.info("=" * 70)
    logging.info("MAE Encoder Evaluation Pipeline")
    logging.info(f"  Checkpoint:   {cfg.CHECKPOINT}")
    logging.info(f"  Dataset root: {cfg.DATASET_ROOT}")
    logging.info(f"  Output dir:   {cfg.OUTPUT_DIR}")
    logging.info(f"  Repr type:    {cfg.REPR_TYPE}  (dim={cfg.feat_dim})")
    logging.info("=" * 70)

    # ── Hardware ────────────────────────────────────────────────────────────
    device = configure_hardware(cfg)

    # ── Class discovery ─────────────────────────────────────────────────────
    id_to_name  = discover_classes(cfg.DATASET_ROOT)
    n_classes   = len(id_to_name)
    class_names = [id_to_name[i] for i in range(n_classes)]

    # ── Dataloaders ─────────────────────────────────────────────────────────
    logging.info("Building dataloaders…")
    train_loader, _ = build_split_loader("train", cfg)
    val_loader,   _ = build_split_loader("valid", cfg)
    test_loader,  _ = build_split_loader("test",  cfg)

    # ── Load encoder ────────────────────────────────────────────────────────
    model = load_encoder(cfg.CHECKPOINT, cfg, device)

    # ── Feature extraction ───────────────────────────────────────────────────
    logging.info("\nExtracting features…")
    t_extract = time.perf_counter()

    X_train_raw, y_train_raw = extract_features(model, train_loader, device, cfg, "train")
    X_val_raw,   y_val_raw   = extract_features(model, val_loader,   device, cfg, "val")
    X_test_raw,  y_test_raw  = extract_features(model, test_loader,  device, cfg, "test")

    logging.info(f"Total extraction time: {time.perf_counter()-t_extract:.1f}s")

    # Filter to labeled samples only
    X_train, y_train = filter_labeled(X_train_raw, y_train_raw)
    X_val,   y_val   = filter_labeled(X_val_raw,   y_val_raw)
    X_test,  y_test  = filter_labeled(X_test_raw,  y_test_raw)

    logging.info(
        f"\nLabeled samples — "
        f"train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}"
    )

    # Free model memory — feature extraction complete
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ─────────────────────────────────────────────────────────────────────────
    # EVALUATIONS
    # ─────────────────────────────────────────────────────────────────────────
    all_metrics = {
        "checkpoint":   cfg.CHECKPOINT,
        "repr_type":    cfg.REPR_TYPE,
        "feat_dim":     cfg.feat_dim,
        "n_classes":    n_classes,
        "class_names":  class_names,
        "n_train":      int(len(X_train)),
        "n_val":        int(len(X_val)),
        "n_test":       int(len(X_test)),
        "timestamp":    datetime.now().isoformat(),
    }

    # ── 1. Linear Probe ─────────────────────────────────────────────────────
    logging.info("\n" + "─" * 60)
    logging.info("LINEAR PROBE")
    logging.info("─" * 60)
    probe_results, probe_clf = run_linear_probe(
        X_train, y_train, X_val, y_val, X_test, y_test,
        class_names, cfg,
    )
    all_metrics["linear_probe"] = {
        k: v for k, v in probe_results.items()
        if k not in ("test_predictions", "test_labels",
                     "classification_report_text")
    }
    all_metrics["linear_probe"]["train_accuracy"] = probe_results["train_accuracy"]
    all_metrics["linear_probe"]["val_accuracy"]   = probe_results["val_accuracy"]
    all_metrics["linear_probe"]["test_accuracy"]  = probe_results["test_accuracy"]
    # Keep report text in metrics as well
    all_metrics["linear_probe"]["classification_report_text"] = \
        probe_results["classification_report_text"]

    test_preds_probe = np.array(probe_results["test_predictions"])
    test_labels_true = np.array(probe_results["test_labels"])

    # ── 2. KNN ──────────────────────────────────────────────────────────────
    logging.info("\n" + "─" * 60)
    logging.info("KNN EVALUATION")
    logging.info("─" * 60)
    knn_results = run_knn(
        X_train, y_train, X_val, y_val, X_test, y_test, cfg.KNN_KS
    )
    all_metrics["knn"] = knn_results

    # ── 3. Silhouette ────────────────────────────────────────────────────────
    logging.info("\n" + "─" * 60)
    logging.info("SILHOUETTE SCORE")
    logging.info("─" * 60)
    # Use val set — representative, avoids data leakage concerns
    sil_results = run_silhouette(X_val, y_val, cfg)
    all_metrics["silhouette"] = sil_results

    # ── Save metrics.json ────────────────────────────────────────────────────
    logging.info("\n" + "─" * 60)
    logging.info("SAVING METRICS")
    logging.info("─" * 60)
    metrics_path = dirs["metrics"] / "metrics.json"
    save_metrics(all_metrics, metrics_path)

    # ─────────────────────────────────────────────────────────────────────────
    # PLOTS
    # ─────────────────────────────────────────────────────────────────────────
    logging.info("\n" + "─" * 60)
    logging.info("GENERATING PLOTS")
    logging.info("─" * 60)

    # Use val set for visualisations (representative, not used for model selection)
    viz_X = X_val
    viz_y = y_val

    # ── Confusion matrix ─────────────────────────────────────────────────────
    save_confusion_matrix(
        test_labels_true, test_preds_probe, class_names,
        save_path = dirs["plots"] / "confusion_matrix_linear_probe.png",
        title     = "Linear Probe — Confusion Matrix (Test Set, Row-Normalised)",
    )

    # ── Silhouette bar chart ──────────────────────────────────────────────────
    save_silhouette_plot(
        viz_X, viz_y,
        global_score = sil_results["silhouette_global"],
        class_names  = class_names,
        save_path    = dirs["plots"] / "silhouette_per_class.png",
    )

    # ── Accuracy summary ─────────────────────────────────────────────────────
    flat_acc = {}
    for k, v in all_metrics.get("linear_probe", {}).items():
        if "accuracy" in k:
            flat_acc[f"linear_probe\n{k}"] = v
    for k, v in all_metrics.get("knn", {}).items():
        if "accuracy" in k:
            flat_acc[k] = v
    save_accuracy_summary(flat_acc, dirs["plots"] / "accuracy_summary.png")

    # ── t-SNE ────────────────────────────────────────────────────────────────
    tsne_coords, tsne_labels = save_tsne(
        viz_X, viz_y, class_names,
        save_path = dirs["plots"] / "tsne_val_embeddings.png",
        cfg       = cfg,
    )

    # ── UMAP ─────────────────────────────────────────────────────────────────
    if not skip_umap:
        umap_coords, umap_labels = save_umap(
            viz_X, viz_y, class_names,
            save_path = dirs["plots"] / "umap_val_embeddings.png",
            cfg       = cfg,
        )
    else:
        logging.info("UMAP skipped (--no-umap flag)")

    # ── Final printed summary ────────────────────────────────────────────────
    logging.info("\n" + "=" * 70)
    logging.info("EVALUATION COMPLETE — RESULTS SUMMARY")
    logging.info("=" * 70)
    lp = all_metrics.get("linear_probe", {})
    logging.info(f"  Linear Probe — Train : {lp.get('train_accuracy', 'N/A'):.2f}%")
    logging.info(f"  Linear Probe — Val   : {lp.get('val_accuracy',   'N/A'):.2f}%")
    logging.info(f"  Linear Probe — Test  : {lp.get('test_accuracy',  'N/A'):.2f}%")
    for k_val in cfg.KNN_KS:
        val_acc  = knn_results.get(f"knn_k{k_val}_val_accuracy",  "N/A")
        test_acc = knn_results.get(f"knn_k{k_val}_test_accuracy", "N/A")
        logging.info(f"  KNN k={k_val:2d}  — Val   : {val_acc:.2f}%")
        logging.info(f"  KNN k={k_val:2d}  — Test  : {test_acc:.2f}%")
    logging.info(
        f"  Silhouette Score (cosine, L2): "
        f"{sil_results.get('silhouette_global', 'N/A'):.4f}"
    )
    logging.info(f"\n  All metrics → {metrics_path}")
    logging.info(f"  All plots   → {dirs['plots']}/")
    logging.info("=" * 70)


if __name__ == "__main__":
    main()
