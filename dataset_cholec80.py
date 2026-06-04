import os
import numpy as np
import torch
from torch.utils.data import Dataset


PHASE_MAP_7 = {
    "Preparation": 0,
    "CalotTriangleDissection": 1,
    "ClippingCutting": 2,
    "GallbladderDissection": 3,
    "GallbladderPackaging": 4,
    "CleaningCoagulation": 5,
    "GallbladderRetraction": 6,
}

TOOLS_HEADER = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


def _read_tsv(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(line.split("\t"))
    return rows


def load_phase_25fps_txt(phase_path: str) -> np.ndarray:
    rows = _read_tsv(phase_path)
    # skip header if present
    if len(rows) > 0 and len(rows[0]) >= 2 and rows[0][0].lower() == "frame":
        rows = rows[1:]

    y = []
    for r in rows:
        if len(r) < 2:
            continue
        lab = r[1].strip()
        if lab not in PHASE_MAP_7:
            raise ValueError(f"Unknown phase label '{lab}' in {phase_path}")
        y.append(PHASE_MAP_7[lab])
    return np.asarray(y, dtype=np.int64)


def load_tool_1hz_txt(tool_path: str) -> np.ndarray:
    rows = _read_tsv(tool_path)
    # header: Frame Grasper Bipolar ...
    if len(rows) > 0 and rows[0][0].lower() == "frame":
        rows = rows[1:]

    arr = []
    for r in rows:
        if len(r) < 8:
            continue
        vals = [float(x) for x in r[1:8]]
        arr.append(vals)
    return np.asarray(arr, dtype=np.float32)  # [T,7]


def degree_from_tools(tools_bin: np.ndarray) -> np.ndarray:
    """
    tools_bin: [T,7] in {0,1} or probabilities
    Returns: degree centrality per tool per time: [T,7]
    Complete graph among active tools => each active node degree=(k-1)/(K-1)
    """
    T, K = tools_bin.shape
    deg = np.zeros_like(tools_bin, dtype=np.float32)
    for t in range(T):
        active = tools_bin[t] > 0.5
        k = int(active.sum())
        if k <= 1:
            continue
        deg[t, active] = (k - 1) / (K - 1)
    return deg


def _find_feature_file(root: str, feature_folder: str, vid: str):
    """
    Try common filenames. Your logs show files like video01_vis_1hz.npy in teacher_cache_swin.
    """
    cand = [
        os.path.join(root, feature_folder, f"{vid}_vis_1hz.npy"),
        os.path.join(root, feature_folder, f"{vid}_swin_1hz.npy"),
        os.path.join(root, feature_folder, f"{vid}_resnet_1hz.npy"),
        os.path.join(root, feature_folder, f"{vid}.npy"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing feature file for {vid} in {os.path.join(root, feature_folder)}")


class Cholec80SeqDataset(Dataset):
    """
    Returns full video sequences (variable length). Collate pads.
    """
    def __init__(self, root: str, video_ids, feature_folder="teacher_cache_swin", use_tools=True, use_degree=True):
        self.root = root
        self.video_ids = list(video_ids)
        self.feature_folder = feature_folder
        self.use_tools = bool(use_tools)
        self.use_degree = bool(use_degree)

        self.phase_dir = os.path.join(root, "phase_annotations")
        self.tool_dir  = os.path.join(root, "tool_annotations")

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]

        feat_path = _find_feature_file(self.root, self.feature_folder, vid)
        Xv = np.load(feat_path).astype(np.float32)  # [T, Dv]

        phase_path = os.path.join(self.phase_dir, f"{vid}-phase.txt")
        y25 = load_phase_25fps_txt(phase_path)

        # downsample 25fps -> 1Hz (stride 25)
        y = y25[::25]

        # tools are already 1Hz in Cholec80
        if self.use_tools:
            tool_path = os.path.join(self.tool_dir, f"{vid}-tool.txt")
            tools = load_tool_1hz_txt(tool_path)  # [T,7]
        else:
            tools = None

        # align lengths
        T = min(len(Xv), len(y))
        if tools is not None:
            T = min(T, len(tools))

        Xv = Xv[:T]
        y  = y[:T]
        if tools is not None:
            tools = tools[:T]

        feats = [Xv]

        if tools is not None:
            feats.append(tools)

        if tools is not None and self.use_degree:
            deg = degree_from_tools(tools)
            feats.append(deg)

        X = np.concatenate(feats, axis=-1).astype(np.float32)  # [T, D_total]

        return vid, torch.from_numpy(X), torch.from_numpy(y)


def pad_collate(batch):
    """
    batch item: (vid, X[T,D], y[T])
    returns:
      vids: list[str]
      Xpad: [B, Tmax, D]
      ypad: [B, Tmax]
      mask: [B, Tmax] float {0,1}
    """
    vids = [b[0] for b in batch]
    Xs   = [b[1] for b in batch]
    ys   = [b[2] for b in batch]

    Tmax = max(x.shape[0] for x in Xs)
    D    = Xs[0].shape[1]
    B    = len(batch)

    Xpad = torch.zeros((B, Tmax, D), dtype=torch.float32)
    ypad = torch.zeros((B, Tmax), dtype=torch.long)
    mask = torch.zeros((B, Tmax), dtype=torch.float32)

    for i, (x, y) in enumerate(zip(Xs, ys)):
        T = x.shape[0]
        Xpad[i, :T] = x
        ypad[i, :T] = y
        mask[i, :T] = 1.0

    return vids, Xpad, ypad, mask