import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_cholec80 import Cholec80SeqDataset, pad_collate
from models_mstcn import MSTCN
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
root = r"C:\Project-HBKU\Phase-project\cholec80"
checkpoint = "checkpoints_cholec80_final/best_model.pt"   # adjust path if needed

# Get input dimension from a sample dataset (use_tools=True, use_degree=False as in training)
sample_ds = Cholec80SeqDataset(root, ["video41"], use_tools=True, use_degree=False)
# Dataset returns (vid, X, y) – 3 items
_, X_sample, _ = sample_ds[0]
d_in = X_sample.shape[-1]
print(f"Input dimension: {d_in}")

model = MSTCN(in_dim=d_in, num_classes=7, stages=5, channels=256, layers=12, dropout=0.3).to(device)
model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()

test_ids = [f"video{i:02d}" for i in range(41, 81)]
test_ds = Cholec80SeqDataset(root, test_ids, use_tools=True, use_degree=False)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=pad_collate, num_workers=0)

all_true = []
all_pred = []

with torch.no_grad():
    for vids, X, y, mask in tqdm(test_loader, desc="Evaluating"):
        X = X.to(device).float()
        y = y.to(device)
        mask = mask.to(device)
        logits = model(X, mask)[-1]
        pred = logits.argmax(-1)
        valid = mask.bool()
        all_true.extend(y[valid].cpu().numpy())
        all_pred.extend(pred[valid].cpu().numpy())

np.save("y_true_cholec80.npy", np.array(all_true))
np.save("y_pred_cholec80.npy", np.array(all_pred))
print(f"Saved predictions: {len(all_true)} frames")