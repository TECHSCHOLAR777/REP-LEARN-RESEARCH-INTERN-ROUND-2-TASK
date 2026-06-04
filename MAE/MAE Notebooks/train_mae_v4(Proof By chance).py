#!/usr/bin/env python3
"""
train_mae.py — Production MAE (Masked Autoencoder) Training Pipeline
Target Hardware: NVIDIA A100-SXM4-40GB | AMD EPYC 7742 | 1TB RAM
PyTorch: 2.6.0 | Python: 3.12.3 | CUDA BF16 supported

Usage:
    python train_mae.py                          # fresh training (all defaults)
    python train_mae.py --epochs 300             # override epochs
    python train_mae.py --resume checkpoint.pth  # resume from checkpoint
    python train_mae.py --batch-size 256         # override batch size
"""

import os
import sys
import gc
import csv
import time
import math
import random
import shutil
import argparse
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T
from PIL import Image
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CENTRALISED CONFIGURATION
# All tuneable parameters live here. Override via CLI or edit this block.
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    # ── Paths ─────────────────────────────────────────────────────────────────
    DATASET_ROOT   = "/workspace/dataset/ROD-Dataset/dataset"
    OUTPUT_DIR     = "/workspace/projects/mae"

    # ── Model Architecture ────────────────────────────────────────────────────
    IMG_SIZE           = 224
    PATCH_SIZE         = 16
    IN_CHANS           = 3
    EMBED_DIM          = 384      # ViT-Small encoder dimension
    ENCODER_DEPTH      = 12       # encoder transformer blocks
    ENCODER_HEADS      = 6
    DECODER_EMBED_DIM  = 192      # lightweight decoder
    DECODER_DEPTH      = 4
    DECODER_HEADS      = 4
    DROP_PATH_RATE     = 0.1      # stochastic depth max rate
    MASK_RATIO         = 0.75     # fraction of patches to mask

    # ── Training ──────────────────────────────────────────────────────────────
    EPOCHS          = 300
    BATCH_SIZE      = 512         # A100 40GB handles 512 comfortably at BF16
    LEARNING_RATE   = 1.5e-4      # scaled: base_lr=1e-4 * batch_size/256
    MIN_LR          = 1e-6
    WEIGHT_DECAY    = 0.05        # AdamW — MAE paper uses 0.05
    WARMUP_EPOCHS   = 40          # cosine warmup (MAE paper: ~40/800 ratio)
    GRAD_CLIP       = 1.0
    EMA_DECAY       = 0.9998      # higher decay for longer runs

    # ── DataLoader ────────────────────────────────────────────────────────────
    NUM_WORKERS     = 16          # 16 per GPU is plenty; avoids GIL contention
    PIN_MEMORY      = True
    PREFETCH_FACTOR = 4
    DROP_LAST       = True

    # ── Checkpointing ─────────────────────────────────────────────────────────
    SAVE_EVERY      = 10          # save periodic checkpoint every N epochs
    LOG_EVERY       = 10          # log throughput stats every N batches
    VIS_EVERY       = 10          # save reconstruction grids every N epochs

    # ── Mixed Precision ───────────────────────────────────────────────────────
    USE_BF16        = True        # A100 natively supports BF16
    USE_TF32        = True        # A100 TF32 for matmul/cuDNN

    # ── Augmentation ──────────────────────────────────────────────────────────
    # These are pretraining augmentations only — more aggressive than eval
    COLOR_JITTER    = (0.4, 0.4, 0.4, 0.1)   # (brightness, contrast, sat, hue)
    GRAYSCALE_P     = 0.2
    HFLIP_P         = 0.5
    VFLIP_P         = 0.1
    BLUR_KERNEL     = 23
    IMAGENET_MEAN   = (0.485, 0.456, 0.406)
    IMAGENET_STD    = (0.229, 0.224, 0.225)

    # Computed at runtime
    @property
    def num_patches(self):
        return (self.IMG_SIZE // self.PATCH_SIZE) ** 2

    @property
    def amp_dtype(self):
        return torch.bfloat16 if self.USE_BF16 else torch.float16


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="MAE Pretraining — Production Pipeline (A100)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs",      type=int,   default=None,
                        help="Total training epochs (overrides Config.EPOCHS)")
    parser.add_argument("--batch-size",  type=int,   default=None,
                        help="Batch size per GPU (overrides Config.BATCH_SIZE)")
    parser.add_argument("--lr",          type=float, default=None,
                        help="Base learning rate")
    parser.add_argument("--resume",      type=str,   default=None,
                        help="Path to checkpoint .pth to resume from")
    parser.add_argument("--mask-ratio",  type=float, default=None,
                        help="MAE mask ratio (default 0.75)")
    parser.add_argument("--workers",     type=int,   default=None,
                        help="DataLoader num_workers")
    parser.add_argument("--output-dir",  type=str,   default=None,
                        help="Output root directory")
    parser.add_argument("--dataset",     type=str,   default=None,
                        help="Dataset root path")
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--no-bf16",     action="store_true",
                        help="Disable BF16 — fall back to FP16")
    return parser.parse_args()


def apply_args_to_config(cfg: Config, args) -> Config:
    if args.epochs     is not None: cfg.EPOCHS       = args.epochs
    if args.batch_size is not None: cfg.BATCH_SIZE    = args.batch_size
    if args.lr         is not None: cfg.LEARNING_RATE = args.lr
    if args.mask_ratio is not None: cfg.MASK_RATIO    = args.mask_ratio
    if args.workers    is not None: cfg.NUM_WORKERS   = args.workers
    if args.output_dir is not None: cfg.OUTPUT_DIR    = args.output_dir
    if args.dataset    is not None: cfg.DATASET_ROOT  = args.dataset
    if args.no_bf16:                cfg.USE_BF16      = False
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: REPRODUCIBILITY & HARDWARE SETUP
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_hardware(cfg: Config) -> torch.device:
    """Enable A100-specific optimisations."""
    if cfg.USE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True   # optimal for fixed input shapes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        logging.info(f"GPU: {props.name}  |  VRAM: {props.total_memory/1e9:.1f}GB")
        logging.info(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
        logging.info(f"Using dtype:    {'bfloat16' if cfg.USE_BF16 else 'float16'}")
    else:
        logging.warning("No CUDA device found — running on CPU (not recommended)")
    return device


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: OUTPUT DIRECTORY STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

def create_output_dirs(cfg: Config) -> dict:
    dirs = {
        "root":            Path(cfg.OUTPUT_DIR),
        "checkpoints":     Path(cfg.OUTPUT_DIR) / "checkpoints",
        "logs":            Path(cfg.OUTPUT_DIR) / "logs",
        "tensorboard":     Path(cfg.OUTPUT_DIR) / "tensorboard",
        "reconstructions": Path(cfg.OUTPUT_DIR) / "reconstructions",
        "configs":         Path(cfg.OUTPUT_DIR) / "configs",
        "outputs":         Path(cfg.OUTPUT_DIR) / "outputs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: LOGGING
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_dir: Path) -> logging.Logger:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"train_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


class CSVLogger:
    """Appends one row per epoch to a CSV file."""
    def __init__(self, path: Path, fieldnames: list):
        self.path = path
        self.fieldnames = fieldnames
        if not path.exists():
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: DATASET
# ─────────────────────────────────────────────────────────────────────────────

class UnlabeledImageDataset(Dataset):
    """
    Loads raw images from a directory.
    No label loading — purely for self-supervised pretraining.
    Supports .jpg / .jpeg / .png.
    """
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(self, img_dir: str, transform=None):
        self.img_dir   = Path(img_dir)
        self.transform = transform
        self.samples   = sorted([
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in self.EXTENSIONS
        ])
        if len(self.samples) == 0:
            raise ValueError(f"No images found in: {img_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        # Robust loading — skip corrupt files instead of crashing the run
        path = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logging.warning(f"Skipping corrupt image {path}: {e}")
            # Return next item — avoids crashing entire epoch on one bad file
            return self.__getitem__((idx + 1) % len(self.samples))
        if self.transform is not None:
            img = self.transform(img)
        return img


def build_train_transform(cfg: Config) -> T.Compose:
    """
    Pretraining augmentation pipeline.
    ColorJitter + RandomGrayscale + GaussianBlur force color-invariant
    representations — essential for the obstacle detection domain where
    color/lighting varies heavily across environments.
    """
    return T.Compose([
        T.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        T.RandomHorizontalFlip(p=cfg.HFLIP_P),
        T.RandomVerticalFlip(p=cfg.VFLIP_P),
        T.ColorJitter(*cfg.COLOR_JITTER),
        T.RandomGrayscale(p=cfg.GRAYSCALE_P),
        T.GaussianBlur(kernel_size=cfg.BLUR_KERNEL, sigma=(0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
    ])


def build_val_transform(cfg: Config) -> T.Compose:
    """Deterministic eval transform — no augmentation."""
    return T.Compose([
        T.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
    ])


def build_dataloaders(cfg: Config):
    """
    Build train and validation dataloaders.

    DataLoader design rationale for this server:
    - num_workers=16: optimal per GPU on EPYC 7742; more workers increases
      GIL contention and IPC overhead without improving throughput
    - pin_memory=True: enables async GPU transfers via DMA
    - persistent_workers=True: eliminates per-epoch worker spawn overhead
    - prefetch_factor=4: keeps GPU fed during fast A100 forward passes
    - non_blocking transfers in training loop for overlap with compute
    """
    train_dir = Path(cfg.DATASET_ROOT) / "train" / "images"
    val_dir   = Path(cfg.DATASET_ROOT) / "valid" / "images"

    train_ds = UnlabeledImageDataset(str(train_dir), transform=build_train_transform(cfg))
    val_ds   = UnlabeledImageDataset(str(val_dir),   transform=build_val_transform(cfg))

    loader_kwargs = dict(
        pin_memory        = cfg.PIN_MEMORY,
        persistent_workers= True,
        prefetch_factor   = cfg.PREFETCH_FACTOR,
        num_workers       = cfg.NUM_WORKERS,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg.BATCH_SIZE,
        shuffle     = True,
        drop_last   = cfg.DROP_LAST,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg.BATCH_SIZE,
        shuffle     = False,
        drop_last   = False,
        **loader_kwargs,
    )

    return train_loader, val_loader, train_ds, val_ds


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    """
    Stochastic Depth (Larsson et al. 2016).
    Drops entire residual paths randomly during training.
    Applied with a linearly increasing rate across encoder blocks.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # Bernoulli mask — divide by keep for expected value preservation
        noise = torch.rand(shape, dtype=x.dtype, device=x.device)
        noise.floor_().div_(keep)
        return x * noise


class TransformerBlock(nn.Module):
    """
    Standard ViT transformer block with pre-norm, MHSA, MLP, and DropPath.
    Uses PyTorch's built-in MultiheadAttention which is flash-attention
    compatible in PyTorch ≥ 2.0 via scaled_dot_product_attention.
    """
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
    """
    ViT-Small MAE (He et al. 2022) with:
    - CLS token for richer downstream representations
    - Stochastic depth across encoder blocks
    - Per-patch normalised reconstruction target
    - Lightweight asymmetric decoder (dim=192, depth=4)

    Architecture audit notes resolved in this implementation:
    1. pos_embed applied to patches BEFORE masking (correct MAE order)
    2. CLS token gets its own positional embedding, never masked
    3. Decoder strips CLS before reconstruction (CLS not a patch)
    4. mask_token count derived from ids_restore, not hardcoded
    5. forward_loss uses per-patch normalisation (original MAE paper §3.2)
    6. Loss only over masked patches (mask=1 for masked)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.patch_size  = cfg.PATCH_SIZE
        self.mask_ratio  = cfg.MASK_RATIO
        self.num_patches = (cfg.IMG_SIZE // cfg.PATCH_SIZE) ** 2
        embed_dim        = cfg.EMBED_DIM

        # ── Encoder ───────────────────────────────────────────────────────────
        # Conv2d patch embedding: equivalent to a linear projection but faster
        self.patch_embed = nn.Conv2d(
            cfg.IN_CHANS, embed_dim,
            kernel_size=cfg.PATCH_SIZE, stride=cfg.PATCH_SIZE
        )
        self.cls_token  = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        # pos_embed[0] = CLS position; pos_embed[1:] = patch positions
        self.pos_embed  = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim) * 0.02
        )

        # Linear drop-path schedule over encoder depth
        dpr = [x.item() for x in
               torch.linspace(0, cfg.DROP_PATH_RATE, cfg.ENCODER_DEPTH)]
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, cfg.ENCODER_HEADS, drop_path=dpr[i])
            for i in range(cfg.ENCODER_DEPTH)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # ── Decoder ───────────────────────────────────────────────────────────
        dec_dim = cfg.DECODER_EMBED_DIM
        self.decoder_embed      = nn.Linear(embed_dim, dec_dim, bias=True)
        self.mask_token         = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        # Decoder pos_embed covers all num_patches positions (no CLS in decoder)
        self.decoder_pos_embed  = nn.Parameter(
            torch.randn(1, self.num_patches, dec_dim) * 0.02
        )
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(dec_dim, cfg.DECODER_HEADS)
            for _ in range(cfg.DECODER_DEPTH)
        ])
        self.decoder_norm = nn.LayerNorm(dec_dim)
        # Predict raw pixel values for each masked patch
        self.decoder_pred = nn.Linear(
            dec_dim, cfg.PATCH_SIZE ** 2 * cfg.IN_CHANS, bias=True
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform for linear layers, zeros for biases (standard ViT)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight.view(m.weight.size(0), -1))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Masking ───────────────────────────────────────────────────────────────

    def random_masking(self, x: torch.Tensor):
        """
        Uniform random masking (He et al. §3.1).
        Returns:
            x_masked   — visible patch tokens [B, len_keep, D]
            mask       — binary [B, L]: 1=masked, 0=visible
            ids_restore— argsort of shuffle for unshuffle in decoder [B, L]
        """
        B, L, D = x.shape
        len_keep    = int(L * (1.0 - self.mask_ratio))
        noise       = torch.rand(B, L, device=x.device)          # uniform shuffle
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep    = ids_shuffle[:, :len_keep]
        x_masked    = torch.gather(
            x, dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )
        # mask: 0=visible, 1=masked (same convention as original MAE paper)
        mask          = torch.ones(B, L, device=x.device)
        mask[:, :len_keep] = 0
        mask          = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    # ── Forward Encoder ───────────────────────────────────────────────────────

    def forward_encoder(self, x: torch.Tensor):
        # 1. Patch embed: [B, C, H, W] → [B, D, h, w] → [B, num_patches, D]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)

        # 2. Add patch positional embeddings BEFORE masking (critical correctness)
        x = x + self.pos_embed[:, 1:, :]                         # skip CLS slot

        # 3. Random masking — operates on patch tokens only
        x, mask, ids_restore = self.random_masking(x)

        # 4. Prepend CLS token with its positional embedding (CLS never masked)
        B   = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        x   = torch.cat([cls, x], dim=1)

        # 5. Transformer encoder blocks
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)
        return x, mask, ids_restore

    # ── Forward Decoder ───────────────────────────────────────────────────────

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor):
        # Strip CLS — decoder works only on patch tokens
        x = x[:, 1:, :]                                          # [B, len_keep, D]

        # Project encoder dim → decoder dim
        x = self.decoder_embed(x)

        # Fill masked positions with learnable mask tokens
        B, L_keep, dec_dim = x.shape
        n_masked    = ids_restore.shape[1] - L_keep
        mask_tokens = self.mask_token.expand(B, n_masked, -1)
        x           = torch.cat([x, mask_tokens], dim=1)

        # Unshuffle to restore original patch order
        x = torch.gather(
            x, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, dec_dim)
        )

        # Add decoder positional embeddings (full sequence, all patches)
        x = x + self.decoder_pos_embed

        # Decoder transformer blocks
        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)

        # Predict pixel values per patch
        return self.decoder_pred(x)                              # [B, num_patches, p²·C]

    # ── Reconstruction Loss ───────────────────────────────────────────────────

    def forward_loss(self, imgs: torch.Tensor, pred: torch.Tensor,
                     mask: torch.Tensor) -> torch.Tensor:
        """
        Per-patch normalised MSE loss over masked patches only.
        (He et al. 2022 §3.2 — normalising per patch improves quality)
        """
        p = self.patch_size
        h = w = imgs.shape[2] // p

        # Reshape image into patch tokens: [B, num_patches, p²·C]
        target = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        target = torch.einsum("nchpwq->nhwcpq", target)
        target = target.reshape(imgs.shape[0], h * w, p * p * 3)

        # Per-patch normalisation (zero mean, unit variance per patch)
        pm     = target.mean(dim=-1, keepdim=True)
        pv     = target.var(dim=-1,  keepdim=True)
        target = (target - pm) / (pv + 1e-6).sqrt()

        # MSE, averaged over masked patches only
        loss   = ((pred - target) ** 2).mean(dim=-1)             # [B, num_patches]
        return (loss * mask).sum() / mask.sum()

    # ── Full Forward ──────────────────────────────────────────────────────────

    def forward(self, imgs: torch.Tensor):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask

    # ── Feature Extraction (for downstream / visualisation) ──────────────────

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass without masking.
        Returns [B, num_patches+1, D] — index 0 is CLS token.
        """
        x   = self.patch_embed(x).flatten(2).transpose(1, 2)
        B   = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        x   = x + self.pos_embed[:, 1:, :]
        x   = torch.cat([cls, x], dim=1)
        for block in self.encoder_blocks:
            x = block(x)
        return self.encoder_norm(x)

    @torch.no_grad()
    def extract_representation(self, x: torch.Tensor) -> torch.Tensor:
        """
        CLS vector concatenated with GAP of patch tokens → [B, 2·D].
        Richer representation for downstream probing or retrieval.
        """
        feats   = self.extract_features(x)
        cls_vec = feats[:, 0, :]
        gap_vec = feats[:, 1:, :].mean(dim=1)
        return torch.cat([cls_vec, gap_vec], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: EXPONENTIAL MOVING AVERAGE
# ─────────────────────────────────────────────────────────────────────────────

class EMA:
    """
    EMA of model weights for smoother checkpoint quality.
    Stored as a dict of shadow parameters to avoid coupling with the model graph.
    Apply/restore pattern lets you evaluate the EMA model without a copy.
    """
    def __init__(self, model: nn.Module, decay: float = 0.9998):
        self.decay  = decay
        self.shadow = {
            n: p.data.clone().detach()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        self._backup: dict = {}

    def update(self, model: nn.Module):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(
                        p.data, alpha=1.0 - self.decay
                    )

    def apply(self, model: nn.Module):
        """Copy EMA weights into model (save originals to _backup)."""
        self._backup = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self._backup[n] = p.data.clone()
                    p.data.copy_(self.shadow[n])

    def restore(self, model: nn.Module):
        """Restore original weights from _backup after apply()."""
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self._backup:
                    p.data.copy_(self._backup[n])
        self._backup = {}

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, sd: dict):
        self.shadow = sd["shadow"]
        self.decay  = sd.get("decay", self.decay)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: LEARNING RATE SCHEDULE
# ─────────────────────────────────────────────────────────────────────────────

def get_lr(epoch: int, cfg: Config) -> float:
    """
    Linear warmup followed by cosine annealing.
    Matches the MAE paper schedule.
    epoch is 1-indexed.
    """
    if epoch <= cfg.WARMUP_EPOCHS:
        # Linear warmup from 0 → peak LR
        return cfg.LEARNING_RATE * epoch / cfg.WARMUP_EPOCHS
    # Cosine decay from peak LR → min LR
    progress = (epoch - cfg.WARMUP_EPOCHS) / (cfg.EPOCHS - cfg.WARMUP_EPOCHS)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.MIN_LR + (cfg.LEARNING_RATE - cfg.MIN_LR) * cosine


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: CHECKPOINTING
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(path: Path, epoch: int, model: nn.Module,
                    optimizer: torch.optim.Optimizer, scaler,
                    ema: EMA, metrics: dict, cfg: Config):
    """
    Saves a complete, resumable checkpoint.
    Includes model, optimizer, scaler, EMA shadow, metrics, and full config.
    """
    ckpt = {
        "epoch":               epoch,
        "model_state_dict":    model.state_dict(),
        "optimizer_state_dict":optimizer.state_dict(),
        "scaler_state_dict":   scaler.state_dict(),
        "ema_state_dict":      ema.state_dict(),
        "metrics":             metrics,
        "config": {
            "EPOCHS":           cfg.EPOCHS,
            "BATCH_SIZE":       cfg.BATCH_SIZE,
            "LEARNING_RATE":    cfg.LEARNING_RATE,
            "WEIGHT_DECAY":     cfg.WEIGHT_DECAY,
            "WARMUP_EPOCHS":    cfg.WARMUP_EPOCHS,
            "MASK_RATIO":       cfg.MASK_RATIO,
            "EMBED_DIM":        cfg.EMBED_DIM,
            "ENCODER_DEPTH":    cfg.ENCODER_DEPTH,
            "DECODER_EMBED_DIM":cfg.DECODER_EMBED_DIM,
            "DECODER_DEPTH":    cfg.DECODER_DEPTH,
            "DROP_PATH_RATE":   cfg.DROP_PATH_RATE,
            "IMG_SIZE":         cfg.IMG_SIZE,
            "PATCH_SIZE":       cfg.PATCH_SIZE,
        },
    }
    torch.save(ckpt, path)


def load_checkpoint(path: str, model: nn.Module,
                    optimizer: torch.optim.Optimizer, scaler,
                    ema: EMA, device: torch.device) -> tuple:
    """
    Load a full checkpoint. Returns (start_epoch, metrics).
    Gracefully handles missing keys for forward compatibility.
    """
    logging.info(f"Loading checkpoint: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=True)

    model.load_state_dict(ckpt["model_state_dict"])

    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    if "ema_state_dict" in ckpt:
        ema.load_state_dict(ckpt["ema_state_dict"])

    start_epoch = ckpt.get("epoch", 0) + 1
    metrics     = ckpt.get("metrics", {"train_loss": [], "val_loss": []})
    logging.info(f"Resumed from epoch {ckpt.get('epoch', 0)}")
    return start_epoch, metrics


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11: VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def save_reconstruction_grid(model: nn.Module, dataset, device: torch.device,
                              save_path: Path, cfg: Config, n_samples: int = 6):
    """
    Saves a grid of (original | masked | reconstructed) image triples.
    Denormalises images back to [0,1] for display.
    Requires matplotlib — skips gracefully if not installed.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")                # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib not installed — skipping reconstruction visualisation")
        return

    model.eval()
    mean = torch.tensor(cfg.IMAGENET_MEAN, device=device).view(3, 1, 1)
    std  = torch.tensor(cfg.IMAGENET_STD,  device=device).view(3, 1, 1)

    p = cfg.PATCH_SIZE
    h = w = cfg.IMG_SIZE // p

    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = [axes]

    for i in range(n_samples):
        idx = random.randint(0, len(dataset) - 1)
        img = dataset[idx]
        if isinstance(img, (list, tuple)):
            img = img[0]
        img = img.unsqueeze(0).to(device)

        _, pred, mask = model(img)

        # Denormalise original
        orig = torch.clamp(img * std + mean, 0, 1).squeeze().cpu().numpy().transpose(1, 2, 0)

        # Masked view: zero out masked patches, keep visible patches as-is
        mask_spatial = (
            mask.unsqueeze(-1)
            .repeat(1, 1, p * p * 3)
            .reshape(1, h, w, 3, p, p)
        )
        mask_spatial = torch.einsum("nhwcpq->nchpwq", mask_spatial).reshape(1, 3, h * p, w * p)
        masked_img = torch.clamp(img * std + mean, 0, 1) * (1 - mask_spatial)
        masked_np  = masked_img.squeeze().cpu().numpy().transpose(1, 2, 0)

        # Reconstruct: un-normalise prediction (per-patch norm was applied during loss)
        # We need to undo per-patch norm using original image stats
        target_flat = img.reshape(1, 3, h, p, w, p)
        target_flat = torch.einsum("nchpwq->nhwcpq", target_flat).reshape(1, h * w, p * p * 3)
        pm = target_flat.mean(dim=-1, keepdim=True)
        pv = target_flat.var(dim=-1,  keepdim=True)
        pred_unnorm = pred * (pv + 1e-6).sqrt() + pm
        pred_img = pred_unnorm.reshape(1, h, w, 3, p, p)
        pred_img = torch.einsum("nhwcpq->nchpwq", pred_img).reshape(1, 3, h * p, w * p)
        rec_np   = torch.clamp(pred_img * std + mean, 0, 1).squeeze().cpu().numpy().transpose(1, 2, 0)

        for ax, im, ttl in zip(axes[i], [orig, masked_np, rec_np],
                               ["Original", f"Masked ({cfg.MASK_RATIO:.0%})", "Reconstructed"]):
            ax.imshow(im)
            ax.set_title(ttl, fontsize=10)
            ax.axis("off")

    plt.suptitle(f"MAE Reconstruction Quality", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved reconstruction grid → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12: VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_validation(model: nn.Module, val_loader: DataLoader,
                   device: torch.device, cfg: Config) -> float:
    """
    Compute MAE reconstruction loss on the validation split.
    Uses the same AMP dtype as training for consistency.
    """
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    amp_dtype  = cfg.amp_dtype

    for imgs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            loss, _, _ = model(imgs)
        total_loss += loss.item()
        n_batches  += 1

    model.train()
    return total_loss / max(n_batches, 1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13: TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    ema:       EMA,
    device:    torch.device,
    epoch:     int,
    cfg:       Config,
    writer:    SummaryWriter,
) -> float:
    """
    Single epoch training loop.
    Returns mean loss over the epoch.

    Key design decisions:
    - .to(device, non_blocking=True): overlaps CPU→GPU transfer with compute
    - torch.autocast with bfloat16: A100 BF16 path via Tensor Cores
    - GradScaler: technically not needed for BF16 (no underflow risk),
      but kept for easy FP16 fallback compatibility
    - zero_grad(set_to_none=True): faster than zeroing; avoids memset
    - clip_grad_norm_: applied on unscaled grads to prevent instability
    - EMA update: every step, after optimizer.step()
    - channels_last not applied: ViT patch-embed is Conv2d with large
      stride; channels_last gives minimal benefit over default contiguous
      layout for this specific pattern
    """
    model.train()
    amp_dtype    = cfg.amp_dtype
    total_loss   = 0.0
    n_batches    = len(loader)
    t_epoch_start = time.perf_counter()
    images_seen  = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:04d}/{cfg.EPOCHS}", leave=False,
                dynamic_ncols=True, unit="batch")

    for batch_idx, imgs in enumerate(pbar):
        t_batch = time.perf_counter()
        imgs    = imgs.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=amp_dtype):
            loss, _, _ = model(imgs)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        ema.update(model)

        loss_val    = loss.item()
        total_loss += loss_val
        images_seen += imgs.shape[0]

        # Batch-level metrics
        pbar.set_postfix({
            "loss": f"{loss_val:.4f}",
            "lr":   f"{optimizer.param_groups[0]['lr']:.2e}",
        })

        # Periodic logging to TensorBoard
        if batch_idx % cfg.LOG_EVERY == 0:
            global_step = (epoch - 1) * n_batches + batch_idx
            elapsed     = time.perf_counter() - t_batch
            throughput  = imgs.shape[0] / elapsed         # img/s this batch

            writer.add_scalar("train/batch_loss",   loss_val,   global_step)
            writer.add_scalar("train/throughput",   throughput, global_step)
            writer.add_scalar("train/lr",
                              optimizer.param_groups[0]["lr"], global_step)

    epoch_loss  = total_loss / n_batches
    epoch_time  = time.perf_counter() - t_epoch_start
    epoch_tput  = images_seen / epoch_time               # overall img/s

    logging.info(
        f"Epoch {epoch:04d}/{cfg.EPOCHS} | "
        f"loss={epoch_loss:.4f} | "
        f"lr={optimizer.param_groups[0]['lr']:.2e} | "
        f"time={epoch_time:.1f}s | "
        f"throughput={epoch_tput:.0f} img/s"
    )

    writer.add_scalar("train/epoch_loss",  epoch_loss,  epoch)
    writer.add_scalar("train/epoch_tput",  epoch_tput,  epoch)

    return epoch_loss


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14: MAIN ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = Config()
    cfg  = apply_args_to_config(cfg, args)

    # ── Reproducibility ────────────────────────────────────────────────────────
    set_seed(args.seed)

    # ── Directories ────────────────────────────────────────────────────────────
    dirs = create_output_dirs(cfg)

    # ── Logging ────────────────────────────────────────────────────────────────
    logger = setup_logging(dirs["logs"])
    logger.info(f"Output directory: {cfg.OUTPUT_DIR}")
    logger.info(f"Dataset root:     {cfg.DATASET_ROOT}")
    logger.info(f"Epochs:           {cfg.EPOCHS}")
    logger.info(f"Batch size:       {cfg.BATCH_SIZE}")
    logger.info(f"Learning rate:    {cfg.LEARNING_RATE}")
    logger.info(f"Mask ratio:       {cfg.MASK_RATIO}")
    logger.info(f"Num workers:      {cfg.NUM_WORKERS}")

    # ── Hardware ───────────────────────────────────────────────────────────────
    device = configure_hardware(cfg)

    # ── Data ───────────────────────────────────────────────────────────────────
    logger.info("Building dataloaders…")
    train_loader, val_loader, train_ds, val_ds = build_dataloaders(cfg)
    logger.info(f"Train: {len(train_ds)} images | {len(train_loader)} batches/epoch")
    logger.info(f"Val:   {len(val_ds)} images   | {len(val_loader)} batches/epoch")

    # ── Model ──────────────────────────────────────────────────────────────────
    logger.info("Building MAE model…")
    model = MaskedAutoencoder(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {total_params:,}")
    logger.info(f"Encoder: ViT-Small (dim={cfg.EMBED_DIM}, depth={cfg.ENCODER_DEPTH}, heads={cfg.ENCODER_HEADS})")
    logger.info(f"Decoder: lightweight (dim={cfg.DECODER_EMBED_DIM}, depth={cfg.DECODER_DEPTH})")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # AdamW with weight decay only on non-norm, non-bias parameters
    # (same exclusion as original ViT/MAE paper)
    decay_params    = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "norm" in name or "bias" in name or name in ("cls_token", "mask_token",
                                                          "pos_embed", "decoder_pos_embed"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.LEARNING_RATE,
        betas=(0.9, 0.95),      # MAE paper uses (0.9, 0.95) not default (0.9, 0.999)
    )

    # ── Scaler ────────────────────────────────────────────────────────────────
    # GradScaler: no-op for BF16 (no underflow), but kept for FP16 fallback
    scaler = torch.amp.GradScaler("cuda", enabled=not cfg.USE_BF16)

    # ── EMA ───────────────────────────────────────────────────────────────────
    ema = EMA(model, decay=cfg.EMA_DECAY)

    # ── CSV Logger ────────────────────────────────────────────────────────────
    csv_path = dirs["logs"] / "training_log.csv"
    csv_log  = CSVLogger(csv_path, fieldnames=[
        "epoch", "train_loss", "val_loss", "lr", "epoch_time_s"
    ])

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=str(dirs["tensorboard"]))

    # ── Metrics accumulator ───────────────────────────────────────────────────
    metrics = {"train_loss": [], "val_loss": []}

    # ── Checkpoint resume ────────────────────────────────────────────────────
    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        resume_path = args.resume
        if not os.path.isabs(resume_path):
            # Also check inside the checkpoints directory
            alt = dirs["checkpoints"] / resume_path
            if alt.exists():
                resume_path = str(alt)
        if not os.path.exists(resume_path):
            logger.error(f"Checkpoint not found: {resume_path}")
            sys.exit(1)
        start_epoch, metrics = load_checkpoint(
            resume_path, model, optimizer, scaler, ema, device
        )
        if metrics.get("val_loss"):
            best_val_loss = min(metrics["val_loss"])

    logger.info(f"Starting training from epoch {start_epoch}")
    logger.info("=" * 70)

    # ─────────────────────────────────────────────────────────────────────────
    # TRAINING LOOP
    # ─────────────────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        epoch_start = time.perf_counter()

        # 1. Adjust LR (manual cosine warmup + anneal — no external scheduler)
        lr = get_lr(epoch, cfg)
        set_lr(optimizer, lr)

        # 2. Train one epoch
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, ema,
            device, epoch, cfg, writer
        )

        # 3. Validation (every epoch — cheap since val set is small)
        val_loss = run_validation(model, val_loader, device, cfg)
        writer.add_scalar("val/epoch_loss", val_loss, epoch)
        logger.info(f"  → Val loss: {val_loss:.4f}")

        # 4. Accumulate metrics
        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)
        epoch_time = time.perf_counter() - epoch_start

        csv_log.log({
            "epoch":        epoch,
            "train_loss":   round(train_loss, 6),
            "val_loss":     round(val_loss,   6),
            "lr":           round(lr, 8),
            "epoch_time_s": round(epoch_time, 1),
        })

        # 5. Save best checkpoint (EMA weights)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ema.apply(model)
            best_path = dirs["checkpoints"] / "best_checkpoint.pth"
            save_checkpoint(best_path, epoch, model, optimizer, scaler, ema, metrics, cfg)
            ema.restore(model)
            logger.info(f"  → New best val loss {best_val_loss:.4f} → saved best_checkpoint.pth")

        # 6. Save latest checkpoint (raw model, every epoch)
        latest_path = dirs["checkpoints"] / "latest_checkpoint.pth"
        save_checkpoint(latest_path, epoch, model, optimizer, scaler, ema, metrics, cfg)

        # 7. Save periodic checkpoint
        if epoch % cfg.SAVE_EVERY == 0:
            periodic_path = dirs["checkpoints"] / f"checkpoint_epoch_{epoch:04d}.pth"
            save_checkpoint(periodic_path, epoch, model, optimizer, scaler, ema, metrics, cfg)
            # Also save EMA-weighted periodic checkpoint
            ema.apply(model)
            ema_path = dirs["checkpoints"] / f"checkpoint_epoch_{epoch:04d}_ema.pth"
            save_checkpoint(ema_path, epoch, model, optimizer, scaler, ema, metrics, cfg)
            ema.restore(model)
            logger.info(f"  → Periodic checkpoint saved: epoch {epoch:04d} (+ EMA)")

        # 8. Reconstruction visualisation
        if epoch % cfg.VIS_EVERY == 0:
            vis_path = dirs["reconstructions"] / f"reconstruction_epoch_{epoch:04d}.png"
            save_reconstruction_grid(model, val_ds, device, vis_path, cfg, n_samples=4)

        gc.collect()

    # ── Final EMA checkpoint ─────────────────────────────────────────────────
    ema.apply(model)
    final_path = dirs["checkpoints"] / "final_ema_checkpoint.pth"
    save_checkpoint(final_path, cfg.EPOCHS, model, optimizer, scaler, ema, metrics, cfg)
    ema.restore(model)
    logger.info(f"Training complete. Final EMA checkpoint → {final_path}")

    writer.close()
    logger.info("=" * 70)
    logger.info("All done.")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
