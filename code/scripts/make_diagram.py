"""Block diagram of the evaluated ActionCLIP pipeline (report Section 4.2)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]  # project folder
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

boxes = [
    ("ARID v1.5 clip\n(MP4, 11 classes)", 0.0),
    ("Uniform sampling\n8 frames", 1.0),
    ("Resize 256, crop 224\nCLIP normalisation", 2.0),
    ("CLIP ViT-B/32\nimage encoder\n(frozen)", 3.0),
    ("meanP temporal\npooling (no params)", 4.0),
    ("Similarity with\n16 x 11 text prompts", 5.0),
    ("Softmax per prompt,\naverage over prompts", 6.0),
    ("Top-1 / Top-5 class\nvs ground truth", 7.0),
]
fig, ax = plt.subplots(figsize=(13, 2.6))
ax.set_xlim(-0.5, 7.5)
ax.set_ylim(-1.2, 1.2)
ax.axis("off")
for text, x in boxes:
    ax.add_patch(FancyBboxPatch((x - 0.42, -0.55), 0.84, 1.1, boxstyle="round,pad=0.03",
                                fc="#e8f0fa", ec="#2d5b8c", lw=1.2))
    ax.text(x, 0.0, text, ha="center", va="center", fontsize=7.6)
for x in range(len(boxes) - 1):
    ax.annotate("", xy=(x + 0.58, 0), xytext=(x + 0.42, 0),
                arrowprops=dict(arrowstyle="->", color="#2d5b8c", lw=1.2))
ax.set_title("Evaluated ActionCLIP pipeline (zero-shot, inference only)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig0_workflow_block_diagram.png", dpi=200)
plt.close(fig)
print("written")
