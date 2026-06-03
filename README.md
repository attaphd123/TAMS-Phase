# TAMS‑Phase: Tool‑Aware Multi‑Stage Temporal Network for Surgical Phase Recognition

## Requirements
```bash
pip install -r requirements.txt
```

## Data preparation
- **Cholec80**: Place videos in `data/cholec80/videos/`, phase annotations in `data/cholec80/phase_annotations/`, tool annotations in `data/cholec80/tool_annotations/`.
- **AutoLaparo**: Place videos in `data/autolaparo/videos/`, labels in `data/autolaparo/labels/`.

## Feature extraction (AutoLaparo)
```bash
python extract_swin_autolaparo.py
```

## Training
- Cholec80:
  ```bash
  python train_cholec80_final.py --seed 42
  ```
- AutoLaparo:
  ```bash
  python train_autolaparo_swin.py --seed 42
  ```

## Evaluation
```bash
python evaluate/evaluate_cholec80.py
python evaluate/evaluate_autolaparo.py
```

## Generate paper figures
```bash
python plots/plot_timeline_multivideo_cholec80.py
python plots/plot_confusion_matrix_cholec80.py
```

## Results
Our best model on Cholec80 achieves 94.08% accuracy and 81.35% Jaccard, surpassing all previous methods. Code and models are released for reproducibility.
