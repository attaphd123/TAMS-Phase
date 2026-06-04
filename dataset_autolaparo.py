# -*- coding: utf-8 -*-
"""
AutoLaparo dataset loader – handles both integer and string phase labels.
"""

import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset

def parse_label_file(label_path):
    """
    Reads label file (frame<tab>phase) and returns list of phase values (as strings).
    """
    phases = []
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith('frame'):
                continue
            parts = re.split(r'\t| +', line)
            if len(parts) < 2:
                continue
            phase_str = parts[1].strip()
            phases.append(phase_str)
    return phases

class AutoLaparoDataset(Dataset):
    def __init__(self, root, video_ids, feature_folder="autolaparo_resnet_cache", label_folder="labels"):
        self.root = root
        self.video_ids = video_ids
        self.feature_folder = feature_folder
        self.label_folder = label_folder

        # Build phase name -> integer mapping from all videos in this dataset
        all_phase_names = set()
        self.video_data = []  # list of (vid, features, raw_phases)
        for vid in video_ids:
            vid_str = f"{vid:02d}"
            feat_path = os.path.join(root, feature_folder, f"{vid_str}_vis_1hz.npy")
            label_path = os.path.join(root, label_folder, f"label_{vid_str}.txt")
            if not os.path.exists(feat_path):
                raise FileNotFoundError(f"Feature missing: {feat_path}")
            if not os.path.exists(label_path):
                raise FileNotFoundError(f"Label missing: {label_path}")
            features = np.load(feat_path).astype(np.float32)
            raw_phases = parse_label_file(label_path)
            # Downsample labels to 1Hz (features are already 1Hz)
            # We'll simply take the first len(features) labels (assuming label file is 25fps and we sampled every 25 frames)
            # But to be robust, we compute the sampling step: label_len / feature_len
            n_labels = len(raw_phases)
            n_feat = features.shape[0]
            if n_labels >= 25 * n_feat:
                # Typical case: label file is 25fps, we sample every 25th label
                sampled_labels = [raw_phases[i] for i in range(0, 25 * n_feat, 25)]
            else:
                # Fallback: truncate
                sampled_labels = raw_phases[:n_feat]
            min_len = min(n_feat, len(sampled_labels))
            features = features[:min_len]
            sampled_labels = sampled_labels[:min_len]
            all_phase_names.update(sampled_labels)
            self.video_data.append((vid_str, features, sampled_labels))

        # Create mapping from phase name to integer (0..C-1)
        sorted_names = sorted(all_phase_names)
        self.phase_to_idx = {name: i for i, name in enumerate(sorted_names)}
        self.num_classes = len(self.phase_to_idx)
        print(f"[AutoLaparo] Detected {self.num_classes} unique phase names:")
        print(f"   {sorted_names}")
        print(f"   Mapping: {self.phase_to_idx}")

        # Convert labels to integer indices
        self.items = []
        for vid_str, features, phases in self.video_data:
            y = np.array([self.phase_to_idx[p] for p in phases], dtype=np.int64)
            self.items.append((vid_str, torch.from_numpy(features).float(), torch.from_numpy(y).long()))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def pad_collate(batch):
    vids, Xs, ys = zip(*batch)
    max_len = max(x.shape[0] for x in Xs)
    dim = Xs[0].shape[1]
    B = len(batch)
    Xpad = torch.zeros((B, max_len, dim), dtype=torch.float32)
    ypad = torch.zeros((B, max_len), dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.bool)   # FIXED: use torch.bool instead of torch.bool_
    for i, (x, y) in enumerate(zip(Xs, ys)):
        T = x.shape[0]
        Xpad[i, :T] = x
        ypad[i, :T] = y
        mask[i, :T] = True
    return vids, Xpad, ypad, mask