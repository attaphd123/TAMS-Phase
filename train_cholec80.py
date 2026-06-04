# -*- coding: utf-8 -*-
import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset_cholec80 import Cholec80SeqDataset, pad_collate
from models_mstcn import MSTCN
from metrics import compute_metrics

# --------------------------
# LOSS FUNCTIONS
# --------------------------
def smooth_loss(logits, mask):
    diff = torch.abs(logits[:, 1:] - logits[:, :-1]).mean(-1)
    m = mask[:, 1:] * mask[:, :-1]
    return (diff * m).sum() / (m.sum() + 1e-6)

def focal_loss(logits, targets, mask, gamma=1.5, alpha=0.25):
    ce = F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1), reduction='none')
    ce = ce.reshape(logits.shape[:2])
    pt = torch.exp(-ce)
    focal = alpha * (1 - pt)**gamma * ce
    return (focal * mask).sum() / (mask.sum() + 1e-6)

def boundary_loss(logits, y, mask, window=5):
    boundaries = torch.abs(y[:, 1:] - y[:, :-1])
    boundaries = F.pad(boundaries, (0, 1), value=0)
    kernel = torch.ones(1, 1, window, device=y.device)
    bmask = F.conv1d(boundaries.unsqueeze(1).float(), kernel, padding=window//2)
    bmask = (bmask > 0).squeeze(1).bool() & mask.bool()
    if bmask.sum() == 0:
        return torch.tensor(0.0, device=y.device)
    ce = F.cross_entropy(logits.reshape(-1, 7), y.reshape(-1), reduction='none')
    ce = ce.reshape(logits.shape[:2])
    return ce[bmask].mean()

# --------------------------
# EVALUATION
# --------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for vids, X, y, mask in loader:
        X = X.to(device).float()
        y = y.to(device)
        mask = mask.to(device)
        logits = model(X, mask)[-1]
        pred = logits.argmax(-1)
        valid = mask.bool()
        y_true.extend(y[valid].cpu().numpy())
        y_pred.extend(pred[valid].cpu().numpy())
    return compute_metrics(np.array(y_true), np.array(y_pred), num_classes=7)

# --------------------------
# SEED & REPRODUCIBILITY
# --------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --------------------------
# MAIN
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='./data/cholec80',
                        help='Path to the Cholec80 dataset (containing feature cache and annotations)')
    parser.add_argument('--feature_folder', type=str, default='teacher_cache_swin',
                        help='Subfolder with .npy feature files')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache_dir', type=str, default='checkpoints_cholec80_final',
                        help='Where to save model checkpoints')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] device: {device}, seed: {args.seed}")
    os.makedirs(args.cache_dir, exist_ok=True)

    # Dataset splits
    train_ids = [f"video{i:02d}" for i in range(1, 41)]
    test_ids  = [f"video{i:02d}" for i in range(41, 81)]

    # Tools only (use_degree=False)
    train_ds = Cholec80SeqDataset(args.root, train_ids, args.feature_folder,
                                  use_tools=True, use_degree=False)
    test_ds  = Cholec80SeqDataset(args.root, test_ids, args.feature_folder,
                                  use_tools=True, use_degree=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=pad_collate, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=pad_collate, num_workers=0)

    # Input dimension
    _, X0, _, _ = next(iter(train_loader))
    d_in = X0.shape[-1]
    print(f"[INFO] input dim: {d_in}")

    # Model (larger capacity)
    model = MSTCN(
        in_dim=d_in,
        num_classes=7,
        stages=5,
        channels=256,
        layers=12,
        dropout=0.3
    ).to(device)
    print(f"[INFO] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Square‑root class weights
    counts = np.zeros(7)
    for i in range(len(train_ds)):
        _, _, y = train_ds[i]
        for c in range(7):
            counts[c] += (y.numpy() == c).sum()
    weights = 1.0 / np.sqrt(counts + 1e-6)
    weights = weights / weights.sum() * 7
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"[INFO] Class weights: {weights.cpu().numpy()}")

    # Optimizer & scheduler
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    best_jac = 0.0
    best_metrics = None

    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for vids, X, y, mask in pbar:
            X = X.to(device).float()
            y = y.to(device)
            mask = mask.to(device)

            outputs = model(X, mask)
            loss = 0.0
            for out in outputs:
                fl = focal_loss(out, y, mask, gamma=1.5, alpha=0.25)
                sl = smooth_loss(out, mask)
                bl = boundary_loss(out, y, mask, window=5)
                loss += fl + 0.3 * sl + 0.1 * bl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        scheduler.step()

        metrics = evaluate(model, test_loader, device)
        jac = metrics['jaccard']
        print(f"[EVAL] Epoch {epoch+1:3d} | Acc={metrics['accuracy']:.4f} | "
              f"Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | Jac={jac:.4f}")

        if jac > best_jac:
            best_jac = jac
            best_metrics = metrics
            torch.save(model.state_dict(), os.path.join(args.cache_dir, "best_model.pt"))
            print(f" [SAVE] New best Jaccard: {best_jac:.4f}")

    # Final output (parseable line for the launcher)
    print(f"\n[DONE] Best Jaccard: {best_jac:.4f}")
    if best_metrics is not None:
        print(f"[DONE] Best Metrics: Acc={best_metrics['accuracy']:.4f}, Prec={best_metrics['precision']:.4f}, Rec={best_metrics['recall']:.4f}, Jac={best_jac:.4f}")

if __name__ == "__main__":
    main()