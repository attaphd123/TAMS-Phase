# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 16:48:15 2026

@author: akhan
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_autolaparo import AutoLaparoDataset, pad_collate
from train_autolaparo_swin import MSTCN   # or copy the class definition
from tqdm import tqdm

device = torch.device('cuda')
root = r"C:\Project-HBKU\AutoLaparo"
checkpoint = "checkpoints_autolaparo_swin/best_model.pt"

# Load dataset to get num_classes and input dim
test_ids = list(range(15, 22))
test_ds = AutoLaparoDataset(root, test_ids, feature_folder='autolaparo_swin_cache')
num_classes = test_ds.num_classes
d_in = 768   # Swin-Tiny

model = MSTCN(in_dim=d_in, num_classes=num_classes, stages=4, channels=192, layers=10, dropout=0.3).to(device)
model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()

test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=pad_collate, num_workers=0)

all_true = []
all_pred = []

with torch.no_grad():
    for vids, X, y, mask in tqdm(test_loader, desc="Evaluating AutoLaparo"):
        X = X.to(device).float()
        y = y.to(device)
        mask = mask.to(device)
        logits = model(X, mask)[-1]
        pred = logits.argmax(-1)
        valid = mask.bool()
        all_true.extend(y[valid].cpu().numpy())
        all_pred.extend(pred[valid].cpu().numpy())

np.save("y_true_autolaparo.npy", np.array(all_true))
np.save("y_pred_autolaparo.npy", np.array(all_pred))
print(f"Saved AutoLaparo predictions: {len(all_true)} frames")