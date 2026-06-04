# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from tqdm import tqdm

ROOT = r"C:\Project-HBKU\AutoLaparo"
VIDEO_DIR = os.path.join(ROOT, "videos")
OUT_DIR = os.path.join(ROOT, "autolaparo_swin_cache")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Load Swin-Tiny without classification head
model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
model.head = nn.Identity()
model.eval().to(DEVICE)

# Preprocessing (same as official Swin)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Determine sampling rate (1Hz)
sample_video = os.path.join(VIDEO_DIR, "01.mp4")
cap = cv2.VideoCapture(sample_video)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()
sample_interval = max(1, int(round(fps / 1)))  # e.g., 25
print(f"Original FPS: {fps}, sampling every {sample_interval} frame(s)")

def extract_video(mp4_path):
    cap = cv2.VideoCapture(mp4_path)
    feats = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = transform(frame_rgb).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feat = model(input_tensor).cpu().numpy().squeeze()
            feats.append(feat)
        frame_idx += 1
    cap.release()
    return np.array(feats, dtype=np.float32)

for vid in range(1, 22):
    vid_str = f"{vid:02d}"
    mp4_path = os.path.join(VIDEO_DIR, f"{vid_str}.mp4")
    out_path = os.path.join(OUT_DIR, f"{vid_str}_vis_1hz.npy")
    if os.path.exists(out_path):
        print(f"Video {vid_str} already extracted, skipping.")
        continue
    print(f"Extracting video {vid_str} ...")
    features = extract_video(mp4_path)
    np.save(out_path, features)
    print(f"  -> Saved {features.shape[0]} frames, dim {features.shape[1]}.")

print("All videos processed.")