# -*- coding: utf-8 -*-


import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from torch.utils.data import DataLoader

# Import only the necessary functions from your dataset module
from dataset_autolaparo import parse_label_file, pad_collate
from train_autolaparo_swin import MSTCN

# =========================================================
# SETTINGS
# =========================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
root = r"C:\Project-HBKU\AutoLaparo"
checkpoint = "checkpoints_autolaparo_swin/best_model.pt"

# Test videos to show (ensure they exist)
video_ids = [15, 20, 19, 21]   # adjust as needed
save_path = "timeline_multivideo_autolaparo.png"

# Force the full 7‑phase mapping as used during training
# (You must know the mapping. From your training output it was:
#   {'1':0, '2':1, '3':2, '4':3, '5':4, '6':5, '7':6})
phase_mapping = {'1':0, '2':1, '3':2, '4':3, '5':4, '6':5, '7':6}
num_classes = 7

# Phase names for legend
phase_names = [f'Phase {i}' for i in range(1, 8)]
phase_colors = [
    '#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78',
    '#2ca02c', '#98df8a', '#d62728'
]

# =========================================================
# HELPER: draw coloured phase bar (normalised to 0‑1)
# =========================================================
def draw_phase_bar(ax, labels, y=0, height=1.0):
    if len(labels) == 0:
        return
    total_frames = len(labels)
    start = 0
    current = labels[0]
    for i in range(1, total_frames):
        if labels[i] != current:
            x_start = start / total_frames
            x_width = (i - start) / total_frames
            ax.add_patch(Rectangle((x_start, y), x_width, height,
                                   color=phase_colors[current], linewidth=0))
            start = i
            current = labels[i]
    # last segment
    x_start = start / total_frames
    x_width = (total_frames - start) / total_frames
    ax.add_patch(Rectangle((x_start, y), x_width, height,
                           color=phase_colors[current], linewidth=0))

# =========================================================
# LOAD MODEL
# =========================================================
d_in = 768   # Swin‑Tiny
model = MSTCN(in_dim=d_in, num_classes=num_classes,
              stages=4, channels=192, layers=10, dropout=0.3).to(device)
model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()

# =========================================================
# INFERENCE FOR EACH TEST VIDEO
# =========================================================
results = {}
for vid in video_ids:
    vid_str = f"{vid:02d}"
    feat_path = os.path.join(root, 'autolaparo_swin_cache', f"{vid_str}_vis_1hz.npy")
    label_path = os.path.join(root, 'labels', f"label_{vid_str}.txt")
    if not os.path.exists(feat_path) or not os.path.exists(label_path):
        print(f"Video {vid}: file(s) missing, skipping")
        continue

    # Load features
    X = np.load(feat_path).astype(np.float32)

    # Load and down‑sample labels (25fps -> 1Hz)
    raw_phases = parse_label_file(label_path)
    # Assume original video is 25fps; features are at 1Hz (every 25th frame).
    # Sample every 25th label.
    n_feat = X.shape[0]
    sampled_labels = [raw_phases[i] for i in range(0, min(25 * n_feat, len(raw_phases)), 25)]
    sampled_labels = sampled_labels[:n_feat]

    # Map phase strings to integer indices using the training mapping
    y = np.array([phase_mapping[p] for p in sampled_labels], dtype=np.int64)

    # Trim to same length
    min_len = min(len(X), len(y))
    X = X[:min_len]
    y = y[:min_len]

    # Run inference
    with torch.no_grad():
        X_t = torch.from_numpy(X).unsqueeze(0).to(device).float()
        mask = torch.ones(1, len(X), dtype=torch.bool).to(device)
        logits = model(X_t, mask)[-1]
        pred = logits.argmax(-1).cpu().numpy().squeeze()

    acc = np.mean(y == pred) * 100.0
    results[vid] = {'gt': y, 'pred': pred, 'acc': acc}
    print(f"Video {vid}: accuracy = {acc:.1f}%")

if not results:
    raise ValueError("No test videos processed")

# =========================================================
# CREATE FIGURE
# =========================================================
n_videos = len(results)
total_rows = n_videos * 2
fig, axes = plt.subplots(total_rows, 1, figsize=(10, 0.6 * total_rows))
if total_rows == 1:
    axes = [axes]

plot_idx = 0
for vid in video_ids:
    if vid not in results:
        continue
    gt = results[vid]['gt']
    pred = results[vid]['pred']
    acc = results[vid]['acc']

    # Ground truth row
    ax_gt = axes[plot_idx]
    draw_phase_bar(ax_gt, gt)
    ax_gt.set_title(f'video{vid}  (GT)', fontsize=9, loc='left', x=0.0, y=1.02, pad=2)
    ax_gt.set_xlim(0.0, 1.0)
    ax_gt.set_ylim(0.0, 1.0)
    ax_gt.set_xticks([])
    ax_gt.set_yticks([])
    for spine in ax_gt.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    plot_idx += 1

    # Prediction row
    ax_pred = axes[plot_idx]
    draw_phase_bar(ax_pred, pred)
    ax_pred.set_title(f'video{vid}  (Pred, acc={acc:.1f}%)', fontsize=9, loc='left', x=0.0, y=1.02, pad=2)
    ax_pred.set_xlim(0.0, 1.0)
    ax_pred.set_ylim(0.0, 1.0)
    ax_pred.set_xticks([])
    ax_pred.set_yticks([])
    for spine in ax_pred.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    plot_idx += 1

plt.tight_layout()
fig.subplots_adjust(bottom=0.15, hspace=0.6)

# Legend
legend_patches = [plt.Rectangle((0, 0), 1, 1, color=phase_colors[i],
                                label=phase_names[i]) for i in range(num_classes)]
fig.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, 0.02),
           ncol=7, fontsize=8, frameon=True, handlelength=1.5, handleheight=0.8)

plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved multi‑video timeline to {save_path}")