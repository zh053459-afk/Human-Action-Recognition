"""Prepare ARID v1.5 clips for ActionCLIP (frames + list file).

- Samples NUM_SEGMENTS frames uniformly from every labelled clip.
- Writes frames as img_00001.jpg ... (the template used by ActionCLIP).
- Writes a list file in ActionCLIP format: "<frame_dir> <num_frames> <label>".
- Writes a label file in ActionCLIP format: "id,name".
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # project folder
RAW = ROOT / "data" / "ARID_raw" / "clips_v1.5"
OUT = ROOT / "data" / "ARID_frames"
LISTS = ROOT / "lists"
NUM_SEGMENTS = 8
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]


def sample_indices(n_frames, k):
    # Uniform segment-centre sampling, identical in spirit to TSN's sampling.
    if n_frames <= 0:
        return None
    seg = n_frames / k
    return [min(int(seg * i + seg / 2), n_frames - 1) for i in range(k)]


def main():
    LISTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LISTS / "arid_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name"])
        for i, c in enumerate(CLASSES):
            w.writerow([i, c])

    rows, skipped = [], 0
    for label, cls in enumerate(CLASSES):
        for mp4 in sorted((RAW / cls).glob("*.mp4")):
            cap = cv2.VideoCapture(str(mp4))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            if len(frames) == 0:
                skipped += 1
                continue
            idx = sample_indices(len(frames), NUM_SEGMENTS)
            clip_dir = OUT / cls / mp4.stem
            clip_dir.mkdir(parents=True, exist_ok=True)
            for j, fi in enumerate(idx, start=1):
                cv2.imwrite(str(clip_dir / f"img_{j:05d}.jpg"), frames[fi])
            # Record the number of saved images, not the length of the video: the
            # loader picks img_XXXXX.jpg indices from this count.
            rows.append((clip_dir.relative_to(ROOT).as_posix(), len(idx), label))
        print(f"{cls}: done", flush=True)

    with open(LISTS / "arid_test.txt", "w", encoding="utf-8") as f:
        for path, n, label in rows:
            f.write(f"{path} {n} {label}\n")
    print(f"clips written={len(rows)} skipped={skipped}")


if __name__ == "__main__":
    sys.exit(main())
