# -*- coding: utf-8 -*-


import subprocess
import sys
import re
import pandas as pd

configs = [
    ("Full_GCPhase", ""),
    ("w/o_smooth", "--no_smooth"),
    ("w/o_boundary", "--no_boundary"),
    ("w/o_class_weights", "--no_class_weights"),
    ("w/o_tools", "--no_tools"),
]

EPOCHS = 100
SEEDS = [42, 123]
TRAIN_SCRIPT = "train_cholec80_fina(ablation).py"

results = []

for seed in SEEDS:
    for name, flags in configs:
        print(f"\n{'='*60}")
        print(f"Running: {name}, seed={seed}")
        cmd = [sys.executable, TRAIN_SCRIPT,
               "--epochs", str(EPOCHS),
               "--seed", str(seed)]
        if flags:
            cmd.extend(flags.split())
        print("Command: ", " ".join(cmd))
        # Run and capture output (text)
        result = subprocess.run(cmd, capture_output=True, text=True)
        # Search the entire stdout for "Best Jaccard:"
        best_jac = None
        for line in result.stdout.splitlines():
            if "Best Jaccard:" in line:
                m = re.search(r"Best Jaccard:\s*([0-9.]+)", line)
                if m:
                    best_jac = float(m.group(1))
                    break
        if best_jac is None:
            print(f"  WARNING: No Best Jaccard found for {name}, seed={seed}")
            # Optionally print last 20 lines of stdout for debugging
            print("Last 20 lines of stdout:")
            for line in result.stdout.splitlines()[-20:]:
                print(line)
        else:
            print(f"  -> Best Jaccard: {best_jac:.4f}")
        results.append({
            "Configuration": name,
            "Seed": seed,
            "Jaccard": best_jac
        })

df = pd.DataFrame(results)
df.to_csv("ablation_cholec80_simple.csv", index=False)

# Summary
summary = df.groupby("Configuration")["Jaccard"].agg(["mean", "std"]).reset_index()
summary.columns = ["Configuration", "Mean_Jaccard", "Std_Jaccard"]
print("\n=== Ablation Summary (Jaccard) ===")
print(summary)
summary.to_csv("ablation_cholec80_summary.csv", index=False)