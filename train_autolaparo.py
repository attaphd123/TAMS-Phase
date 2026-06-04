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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, jaccard_score

# --------------------------
# Dataset loader (assumes dataset_autolaparo.py in same folder)
# --------------------------
from dataset_autolaparo import AutoLaparoDataset, pad_collate

# --------------------------
# Metrics (embedded)
# --------------------------
def compute_metrics(y_true, y_pred, num_classes):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    jac = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'jaccard': jac, 'f1': f1}

# --------------------------
# MS‑TCN (same as before)
# --------------------------
class DilatedResidualLayer(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.norm(out)
        return self.relu(out + residual)

class SingleStageTCN(nn.Module):
    def __init__(self, in_dim, channels, num_classes, layers, dropout):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.layers = nn.ModuleList([
            DilatedResidualLayer(channels, dilation=2**i, dropout=dropout)
            for i in range(layers)
        ])
        self.out = nn.Conv1d(channels, num_classes, kernel_size=1)

    def forward(self, x):
        x = x.transpose(1, 2)
        out = self.inp(x)
        for layer in self.layers:
            out = layer(out)
        out = self.out(out)
        return out.transpose(1, 2)

class MSTCN(nn.Module):
    def __init__(self, in_dim, num_classes, stages=4, channels=192, layers=10, dropout=0.3):
        super().__init__()
        self.stage1 = SingleStageTCN(in_dim, channels, num_classes, layers, dropout)
        self.stages = nn.ModuleList([
            SingleStageTCN(num_classes, channels, num_classes, layers, dropout)
            for _ in range(stages - 1)
        ])

    def forward(self, x, mask=None):
        outputs = []
        out = self.stage1(x)
        outputs.append(out)
        for stage in self.stages:
            out = stage(F.softmax(out, dim=-1))
            outputs.append(out)
        return outputs

# --------------------------
# Loss functions
# --------------------------
def smooth_loss(logits, mask):
    diff = torch.abs(logits[:, 1:] - logits[:, :-1]).mean(-1)
    m = mask[:, 1:] * mask[:, :-1]
    return (diff * m).sum() / (m.sum() + 1e-6)

def focal_loss(logits, targets, mask, gamma=1.5, alpha=0.25, num_classes=None):
    ce = F.cross_entropy(logits.reshape(-1, num_classes), targets.reshape(-1), reduction='none')
    ce = ce.reshape(logits.shape[:2])
    pt = torch.exp(-ce)
    focal = alpha * (1 - pt)**gamma * ce
    return (focal * mask).sum() / (mask.sum() + 1e-6)

def boundary_loss(logits, y, mask, window=5, num_classes=None):
    boundaries = torch.abs(y[:, 1:] - y[:, :-1])
    boundaries = F.pad(boundaries, (0, 1), value=0)
    kernel = torch.ones(1, 1, window, device=y.device)
    bmask = F.conv1d(boundaries.unsqueeze(1).float(), kernel, padding=window//2)
    bmask = (bmask > 0).squeeze(1).bool() & mask.bool()
    if bmask.sum() == 0:
        return torch.tensor(0.0, device=y.device)
    ce = F.cross_entropy(logits.reshape(-1, num_classes), y.reshape(-1), reduction='none')
    ce = ce.reshape(logits.shape[:2])
    return ce[bmask].mean()

# --------------------------
# Evaluation
# --------------------------
@torch.no_grad()
def evaluate(model, loader, device, num_classes):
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
    return compute_metrics(np.array(y_true), np.array(y_pred), num_classes=num_classes)

# --------------------------
# Seed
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
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=r"C:\Project-HBKU\AutoLaparo")
    parser.add_argument('--feature_folder', type=str, default='autolaparo_swin_cache')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache_dir', type=str, default='checkpoints_autolaparo_swin')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] device: {device}, seed: {args.seed}")
    os.makedirs(args.cache_dir, exist_ok=True)

    # Split: 14 train, 7 test
    train_ids = list(range(1, 15))
    test_ids  = list(range(15, 22))

    train_ds = AutoLaparoDataset(args.root, train_ids, feature_folder=args.feature_folder)
    test_ds  = AutoLaparoDataset(args.root, test_ids, feature_folder=args.feature_folder)

    num_classes = train_ds.num_classes
    print(f"[INFO] Number of classes: {num_classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=pad_collate, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=pad_collate, num_workers=0)

    # Input dimension (Swin-Tiny: 768)
    d_in = 768
    print(f"[INFO] Input dim: {d_in}")

    # Model
    model = MSTCN(in_dim=d_in, num_classes=num_classes,
                  stages=4, channels=192, layers=10, dropout=0.3).to(device)
    print(f"[INFO] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Class weights (square‑root)
    counts = np.zeros(num_classes)
    for i in range(len(train_ds)):
        _, _, y = train_ds[i]
        for c in range(num_classes):
            counts[c] += (y.numpy() == c).sum()
    counts = np.maximum(counts, 1)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.sum() * num_classes
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"[INFO] Class weights: {weights.cpu().numpy()}")

    # Loss for plain CE (if needed for ablations, but here we always use focal)
    # ce_loss = nn.CrossEntropyLoss(weight=weights, reduction='none')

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
                fl = focal_loss(out, y, mask, gamma=1.5, alpha=0.25, num_classes=num_classes)
                sl = smooth_loss(out, mask)
                bl = boundary_loss(out, y, mask, window=5, num_classes=num_classes)
                loss += fl + 0.3 * sl + 0.1 * bl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        scheduler.step()
        metrics = evaluate(model, test_loader, device, num_classes)
        jac = metrics['jaccard']
        print(f"[EVAL] Epoch {epoch+1:3d} | Acc={metrics['accuracy']:.4f} | "
              f"Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | Jac={jac:.4f}")

        if jac > best_jac:
            best_jac = jac
            best_metrics = metrics
            torch.save(model.state_dict(), os.path.join(args.cache_dir, "best_model.pt"))
            print(f" [SAVE] New best Jaccard: {best_jac:.4f}")

    # Final output (parseable by ablation launcher)
    print(f"\n[DONE] Best Jaccard: {best_jac:.4f}")
    if best_metrics is not None:
        print(f"[DONE] Best Metrics: Acc={best_metrics['accuracy']:.4f}, Prec={best_metrics['precision']:.4f}, Rec={best_metrics['recall']:.4f}, Jac={best_jac:.4f}")

if __name__ == "__main__":
    main()