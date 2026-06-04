# -*- coding: utf-8 -*-


import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from torch.utils.data import DataLoader

from dataset_cholec80 import Cholec80SeqDataset, pad_collate
from models_mstcn import MSTCN

# =========================================================
# SETTINGS
# =========================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
root = r"C:\Project-HBKU\Phase-project\cholec80"
checkpoint = "checkpoints_cholec80_final/best_model.pt"

# List of test videos to show (Ordered exactly as in the reference image)
video_ids = [46, 44, 58, 63]  
save_path = "timeline_multivideo_cholec80.png"

# Phase Names for labeling 1 to 7
phase_names = [f'Phase {i}' for i in range(1, 8)]
num_phases = len(phase_names)

# Colors matched precisely to the target image
phase_colors = [
    '#1f77b4',  # Phase 1: Muted Blue
    '#aec7e8',  # Phase 2: Light Blue
    '#ff7f0e',  # Phase 3: Dark Orange
    '#ffbb78',  # Phase 4: Light Peach
    '#2ca02c',  # Phase 5: Forest Green
    '#98df8a',  # Phase 6: Light Green
    '#d62728'   # Phase 7: Crimson Red
]

# =========================================================
# HELPER: draw coloured phase bar scaled to 0-1 range
# =========================================================
def draw_phase_bar(ax, labels, y=0, height=1.0):
    if len(labels) == 0:
        return
    
    total_frames = len(labels)
    start = 0
    current = labels[0]
    
    for i in range(1, total_frames):
        if labels[i] != current:
            # Normalize coordinates to stretch the entire width uniformly
            x_start = start / total_frames
            x_width = (i - start) / total_frames
            ax.add_patch(Rectangle((x_start, y), x_width, height,
                                   color=phase_colors[current], linewidth=0))
            start = i
            current = labels[i]
            
    # Draw last segment
    x_start = start / total_frames
    x_width = (total_frames - start) / total_frames
    ax.add_patch(Rectangle((x_start, y), x_width, height,
                           color=phase_colors[current], linewidth=0))

# =========================================================
# LOAD MODEL (once)
# =========================================================
sample_ds = Cholec80SeqDataset(root, ["video41"], use_tools=True, use_degree=False)
_, X_sample, _ = sample_ds[0]
d_in = X_sample.shape[-1]

model = MSTCN(in_dim=d_in, num_classes=7, stages=5, channels=256, layers=12, dropout=0.3).to(device)
model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()

# =========================================================
# COLLECT PREDICTIONS FOR ALL VIDEOS
# =========================================================
results = {}  
for vid in video_ids:
    vid_str = f"video{vid:02d}"
    test_ds = Cholec80SeqDataset(root, [vid_str], use_tools=True, use_degree=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=pad_collate)
    with torch.no_grad():
        for vids, X, y, mask in test_loader:
            X = X.to(device).float()
            y = y.to(device)
            mask = mask.to(device)
            logits = model(X, mask)[-1]
            pred = logits.argmax(-1)
            valid = mask.bool()
            gt = y[valid].cpu().numpy()
            pred = pred[valid].cpu().numpy()
            
            # Calculate actual accuracy percentage
            acc = np.mean(gt == pred) * 100.0
            results[vid] = {'gt': gt, 'pred': pred, 'acc': acc}
            break

# =========================================================
# CREATE FIGURE WITH INDEPENDENT SUBPLOTS
# =========================================================
# 2 subplots (GT & Pred) per video
n_videos = len(video_ids)
total_rows = n_videos * 2

fig, axes = plt.subplots(total_rows, 1, figsize=(10, 0.6 * total_rows))

plot_idx = 0
for vid in video_ids:
    gt = results[vid]['gt']
    pred = results[vid]['pred']
    acc = results[vid]['acc']
    
    # ------------------ GROUND TRUTH AXIS ------------------
    ax_gt = axes[plot_idx]
    draw_phase_bar(ax_gt, gt)
    ax_gt.set_title(f'video{vid}  (GT)', fontsize=9, loc='left', x=0.0, y=1.02, pad=2)
    
    # Clean up formatting
    ax_gt.set_xlim(0.0, 1.0)
    ax_gt.set_ylim(0.0, 1.0)
    ax_gt.set_xticks([])
    ax_gt.set_yticks([])
    # Keep thin black border frames visible
    for spine in ax_gt.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        
    plot_idx += 1
    
    # ------------------ PREDICTION AXIS ------------------
    ax_pred = axes[plot_idx]
    draw_phase_bar(ax_pred, pred)
    ax_pred.set_title(f'video{vid}  (Pred, acc={acc:.1f}%)', fontsize=9, loc='left', x=0.0, y=1.02, pad=2)
    
    # Clean up formatting
    ax_pred.set_xlim(0.0, 1.0)
    ax_pred.set_ylim(0.0, 1.0)
    ax_pred.set_xticks([])
    ax_pred.set_yticks([])
    for spine in ax_pred.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        
    plot_idx += 1

# Adjust layouts to leave room for the bottom legend
plt.tight_layout()
fig.subplots_adjust(bottom=0.15, hspace=0.6)

# =========================================================
# HORIZONTAL LEGEND PLACEMENT (BOTTOM CENTER)
# =========================================================
legend_patches = [plt.Rectangle((0, 0), 1, 1, color=phase_colors[i], label=phase_names[i]) for i in range(num_phases)]
fig.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, 0.02),
           ncol=7, fontsize=8, frameon=True, handlelength=1.5, handleheight=0.8)

# Save plot output
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved matched multi‑video timeline to {save_path}")