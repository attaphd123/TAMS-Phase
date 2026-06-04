# -*- coding: utf-8 -*-


import numpy as np

def compute_metrics(y_true, y_pred, num_classes=7):

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    assert y_true.shape == y_pred.shape, "y_true and y_pred must have same length"

    accuracy = float((y_true == y_pred).mean())

    eps = 1e-12
    precisions, recalls, jaccards = [], [], []
    per_class = []

    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        jaccard = tp / (tp + fp + fn + eps)

        precisions.append(precision)
        recalls.append(recall)
        jaccards.append(jaccard)

        per_class.append({
            "class": int(c),
            "precision": float(precision),
            "recall": float(recall),
            "jaccard": float(jaccard),
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
        })

    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "jaccard": float(np.mean(jaccards)),
        "per_class": per_class
    }
