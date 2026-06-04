# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

y_true = np.load("y_true_autolaparo.npy")
y_pred = np.load("y_pred_autolaparo.npy")

# Phase names for AutoLaparo (7 phases? Actually your mapping gave 7 classes)
# Adjust based on your mapping output (e.g., '1','2',...,'7')
phase_names = ['Phase1', 'Phase2', 'Phase3', 'Phase4', 'Phase5', 'Phase6', 'Phase7']

cm = confusion_matrix(y_true, y_pred, normalize='true')
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=phase_names, yticklabels=phase_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('AutoLaparo – Normalised Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_autolaparo.pdf', dpi=300)
plt.show()