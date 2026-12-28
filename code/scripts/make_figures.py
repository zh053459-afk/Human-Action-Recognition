"""Figures for the Phase 1 report, built from the evaluation outputs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # project folder
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]

cm = np.loadtxt(RES / "arid_zero_shot_confusion.csv", delimiter=",", dtype=int)
row_norm = cm / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(CLASSES)))
ax.set_yticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES, rotation=45, ha="right")
ax.set_yticklabels(CLASSES)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title("ActionCLIP zero-shot on ARID v1.5 (row-normalised, %)")
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{row_norm[i, j]:.0f}", ha="center", va="center",
                color="white" if row_norm[i, j] > 50 else "black", fontsize=7)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(FIG / "fig1_confusion_matrix.png", dpi=200)
plt.close(fig)

f1 = []
with open(RES / "arid_zero_shot_classification_report.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if parts and parts[0] in CLASSES:
            f1.append(float(parts[3]))
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.bar(CLASSES, np.array(f1) * 100, color="#4a7bb7")
ax.set_ylabel("F1-score (%)")
ax.set_title("Per-class F1 (zero-shot ActionCLIP, ARID v1.5, all labelled clips)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(FIG / "fig2_per_class_f1.png", dpi=200)
plt.close(fig)
print("figures written to", FIG)
