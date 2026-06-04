import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

y_true = np.load("y_true_cholec80.npy")
y_pred = np.load("y_pred_cholec80.npy")

# Phase names in order (0-6) as per your dataset
phase_names = ['Prep', 'Calot', 'Clip', 'GB Diss', 'GB Pack', 'Clean', 'GB Ret']

cm = confusion_matrix(y_true, y_pred, normalize='true')
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=phase_names, yticklabels=phase_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Cholec80 – Normalised Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_cholec80.pdf', dpi=300)
plt.show()