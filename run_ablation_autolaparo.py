# -*- coding: utf-8 -*-

import subprocess, sys, re, pandas as pd

configs = [
    ("Full_GCPhase", ""),
    ("w/o_smooth", "--no_smooth"),
    ("w/o_boundary", "--no_boundary"),
]
EPOCHS = 40
SEEDS = [42, 123]
TRAIN_SCRIPT = "train_autolaparo_swin(ablation).py"  
results = []

for seed in SEEDS:
    for name, flags in configs:
        print(f"\nRunning: {name}, seed={seed}")
        cmd = [sys.executable, TRAIN_SCRIPT, "--epochs", str(EPOCHS), "--seed", str(seed)]
        if flags:
            cmd.extend(flags.split())
        result = subprocess.run(cmd, capture_output=True, text=True)
        best_jac = None
        for line in result.stdout.splitlines():
            if "Best Jaccard:" in line:
                m = re.search(r"Best Jaccard:\s*([0-9.]+)", line)
                if m:
                    best_jac = float(m.group(1))
                    break
        results.append({"Configuration": name, "Seed": seed, "Jaccard": best_jac})
        print(f"  -> Best Jaccard: {best_jac}")

df = pd.DataFrame(results)
df.to_csv("ablation_autolaparo.csv", index=False)
print(df.groupby("Configuration")["Jaccard"].agg(["mean", "std"]))