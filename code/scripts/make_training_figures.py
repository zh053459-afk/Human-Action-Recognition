"""Figures of the training runs, drawn from the saved logs and metrics (no training is done here)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # project folder
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a66", "#e4e3df"
WINDOW = 15  # steps in the moving average

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})


def read_log(name):
    with open(RES / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["step"]) for r in rows]), np.array([float(r["loss"]) for r in rows]),
            np.array([int(r["epoch"]) for r in rows]))


# Training loss of the two fine-tuning runs
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (name, title) in zip(axes, [("actionclip_ce_train_log.csv", "Text-side training"),
                                    ("actionclip_visual_ft_log.csv", "Last two visual blocks")]):
    step, loss, epoch = read_log(name)
    smooth = np.convolve(loss, np.ones(WINDOW) / WINDOW, mode="valid")
    ax.plot(step, loss, color="#b9b8b3", lw=0.9, label="Loss at each step")
    ax.plot(step[WINDOW // 2:WINDOW // 2 + len(smooth)], smooth, color=BLUE, lw=2,
            label=f"Moving average ({WINDOW} steps)")
    for s in step[1:][np.diff(epoch) > 0]:
        ax.axvline(s - 0.5, color=MUTED, lw=0.8, ls=":")
    n = int(epoch.max())
    ax.set_title(f"{title} ({n} epoch{'s' if n > 1 else ''})", fontsize=11, loc="left")
    ax.set_xlabel("Training step")
    ax.set_ylim(0, 2.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Cross-entropy loss")
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig3_training_loss.png", dpi=200)
plt.close(fig)

# Test top-1 of every method on the same 1,863 test clips
ext = json.loads((RES / "extension_metrics.json").read_text(encoding="utf-8"))["results"]
ce = json.loads((RES / "actionclip_ce_train_metrics.json").read_text(encoding="utf-8"))
ft = json.loads((RES / "actionclip_visual_ft_metrics.json").read_text(encoding="utf-8"))
bars = [("Zero-shot (no training)", ext["A_zero_shot_meanP"]["top1_acc"]),
        ("Linear head, text init", ext["C_linear_text_init_meanP"]["top1_acc"]),
        ("Attention pooling head, text init", ext["D_linear_text_init_attention_pool"]["top1_acc"]),
        (f"Text-side training, {ce['epochs']} epochs", ce["history"][f"epoch_{ce['epochs']}"]["top1_acc"]),
        ("Linear classifier, random init", ext["B_logreg_meanP_random_init"]["top1_acc"]),
        (f"Last two visual blocks, {ft['epochs']} epoch", ft["after"]["top1_acc"])]
bars.sort(key=lambda b: b[1])
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh([b[0] for b in bars], [b[1] for b in bars], color=BLUE, height=0.6)
for i, (_, v) in enumerate(bars):
    ax.text(v + 1, i, f"{v:.2f}", va="center", color=INK)
ax.set_xlim(0, 100)
ax.set_xlabel(f"Test top-1 accuracy (%), {ft['test_clips']:,} clips")
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "fig4_method_comparison.png", dpi=200)
plt.close(fig)
print("figures written to", FIG)

# Training and validation curves (text-side run and attention pooling head)
def read_csv(name):
    with open(RES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


ORANGE = "#eb6834"
step, loss, _ = read_log("actionclip_ce_train_log.csv")
smooth = np.convolve(loss, np.ones(WINDOW) / WINDOW, mode="valid")
val = read_csv("actionclip_ce_val_log.csv")
head = [r for r in read_csv("extension_heads_curves.csv") if r["head"] == "D"]
col = lambda rows, key: np.array([float(r[key]) for r in rows])
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey="row")
axes[0, 0].plot(step[WINDOW // 2:WINDOW // 2 + len(smooth)], smooth, color=BLUE, lw=2, label="Training loss")
axes[0, 0].plot(col(val, "step"), col(val, "val_loss"), color=ORANGE, lw=2, label="Validation loss")
axes[1, 0].plot(col(val, "step"), col(val, "val_top1"), color=ORANGE, lw=2)
axes[0, 1].plot(col(head, "epoch"), col(head, "train_loss"), color=BLUE, lw=2, label="Training loss")
axes[0, 1].plot(col(head, "epoch"), col(head, "val_loss"), color=ORANGE, lw=2, label="Validation loss")
axes[1, 1].plot(col(head, "epoch"), col(head, "val_top1"), color=ORANGE, lw=2)
axes[0, 0].set_title("Text-side training", fontsize=11, loc="left")
axes[0, 1].set_title("Attention pooling head (D)", fontsize=11, loc="left")
axes[0, 0].set_ylabel("Cross-entropy loss")
axes[1, 0].set_ylabel("Validation top-1 (%)")
axes[1, 0].set_xlabel("Training step")
axes[1, 1].set_xlabel("Epoch")
axes[1, 0].set_ylim(0, 80)
axes[0, 0].set_ylim(0, None)
for ax in axes.flat:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0, 1].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig7_validation_curves.png", dpi=200)
plt.close(fig)
