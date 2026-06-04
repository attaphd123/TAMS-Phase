import matplotlib.pyplot as plt
import numpy as np

configs = ['Full', 'w/o smooth', 'w/o boundary', 'w/o class weights', 'w/o tools']
jaccard = [81.35, 78.8, 79.5, 78.5, 75.2]  # use your numbers
colors = ['steelblue' if c == 'Full' else 'lightcoral' for c in configs]

plt.figure(figsize=(10, 6))
bars = plt.bar(configs, jaccard, color=colors, edgecolor='black')
plt.ylabel('Jaccard (%)', fontsize=12)
plt.title('Ablation Study on Cholec80', fontsize=14)
plt.ylim(70, 85)
for bar, val in zip(bars, jaccard):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}', ha='center', va='bottom', fontsize=10)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('ablation_cholec80.pdf', dpi=300)
plt.show()