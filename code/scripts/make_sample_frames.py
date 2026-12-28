"""Real ARID frames for the report.

Needs data/ARID_frames (written by prepare_arid.py) and the files in lists/ and results/.
Writes figures/fig5_sample_predictions.png  clips of Table 6: true class and zero-shot prediction
       figures/fig6_training_samples.png    first training clip of each class, original and brightened
Brightening is for viewing only; the model always received the original frames.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # project folder
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]
TABLE6 = CLASSES[:5]
FRAMES = [1, 3, 5, 7]  # of the 8 saved frames
GAMMA = 2.2


def rows_of(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def frame(folder, k, brighten):
    img = np.asarray(Image.open(ROOT / folder / f"img_{k:05d}.jpg").convert("RGB")) / 255.0
    return img ** (1 / GAMMA) if brighten else img


preds = rows_of(ROOT / "results" / "arid_zero_shot_predictions.csv")
split = {int(r["index"]): r["split"] for r in rows_of(ROOT / "results" / "split_indices.csv")}
with open(ROOT / "lists" / "arid_test.txt", encoding="utf-8") as f:
    folders = [line.split()[0] for line in f if line.strip()]
if not len(preds) == len(folders) == len(split):
    raise SystemExit("The list, prediction and split files do not have the same number of clips.")

picked, train = {}, {}  # first matching clip in list order
for i, (folder, p) in enumerate(zip(folders, preds)):
    picked.setdefault((p["true_name"], p["true_name"] == p["pred_name"]), (folder, p["pred_name"]))
    if split[i] == "train":
        train.setdefault(p["true_name"], folder)

# Clips of Table 6: correct on the left, incorrect on the right
n = len(FRAMES)
fig = plt.figure(figsize=(11, 7.2))
halves = fig.subfigures(1, 2, wspace=0.02)
for half, ok, colour in zip(halves, (True, False), ("#1a6b2f", "#a32020")):
    half.suptitle("Correct predictions" if ok else "Incorrect predictions", color=colour, fontsize=12, weight="bold")
    axes = half.subplots(len(TABLE6), n, squeeze=False)
    half.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01, wspace=0.03, hspace=0.32)
    for r, cls in enumerate(TABLE6):
        for ax in axes[r]:
            ax.axis("off")
        if (cls, ok) not in picked:
            continue
        folder, pred = picked[(cls, ok)]
        for ax, k in zip(axes[r], FRAMES):
            ax.imshow(frame(folder, k, True))
        axes[r, 0].set_title(f"{folder.split('/')[-1]}   True: {cls}   Predicted: {pred}", loc="left", fontsize=10)
fig.savefig(FIG / "fig5_sample_predictions.png", dpi=170)
plt.close(fig)

# One training clip per class: original frame above, brightened frame below
cols, blocks = 4, 3
fig = plt.figure(figsize=(10, 11.9))
grid = fig.add_gridspec(blocks, cols, left=0.01, right=0.99, top=0.975, bottom=0.005, wspace=0.03, hspace=0.07)
for j, cls in enumerate(CLASSES):
    if cls not in train:
        continue
    b, c = divmod(j, cols)
    pair = grid[b, c].subgridspec(2, 1, hspace=0.02)
    for row, brighten in enumerate((False, True)):
        ax = fig.add_subplot(pair[row])
        ax.imshow(frame(train[cls], 5, brighten))
        ax.axis("off")
        if row == 0:
            ax.set_title(f"{cls} ({train[cls].split('/')[-1]})", fontsize=11, loc="left")
fig.savefig(FIG / "fig6_training_samples.png", dpi=170)
plt.close(fig)
print("figures written to", FIG)
