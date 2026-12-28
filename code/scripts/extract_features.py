"""Cache CLIP ViT-B/32 frame embeddings for every ARID clip (ActionCLIP's own preprocessing).

Output: features/clip_b32_frames.npy  shape (N, 8, 512), float32
        features/clip_b32_labels.npy  shape (N,)
        features/clip_b32_paths.txt   one clip directory per line (same order)
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project folder
ACTIONCLIP = str(ROOT / "code" / "ActionCLIP_official_modified")
OUT = str(ROOT / "features")
sys.path.insert(0, ACTIONCLIP)
os.chdir(ROOT)  # list and config paths are relative to the project folder

import clip
import numpy as np
import torch
import yaml
from dotmap import DotMap
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import Action_DATASETS
from utils.Augmentation import get_augmentation

CFG = "code/configs/arid_zero_shot_cpu.yaml"


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(CFG, "r", encoding="utf-8") as f:
        config = DotMap(yaml.safe_load(f))
    torch.set_num_threads(os.cpu_count())
    model, _ = clip.load(config.network.arch, device="cpu", jit=False)
    model = model.float().eval()
    tfm = get_augmentation(False, config)
    ds = Action_DATASETS(config.data.val_list, config.data.label_list,
                         num_segments=config.data.num_segments,
                         image_tmpl=config.data.image_tmpl, transform=tfm, random_shift=False)
    loader = DataLoader(ds, batch_size=config.data.batch_size, shuffle=False, num_workers=0)

    feats, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for image, class_id in tqdm(loader):
            b = class_id.shape[0]
            image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            _, t, c, h, w = image.size()
            f = model.encode_image(image.view(-1, c, h, w)).float().view(b, t, -1)
            feats.append(f.numpy().astype(np.float32))
            labels.extend(class_id.tolist())
    X = np.concatenate(feats, axis=0)
    y = np.array(labels, dtype=np.int64)
    np.save(os.path.join(OUT, "clip_b32_frames.npy"), X)
    np.save(os.path.join(OUT, "clip_b32_labels.npy"), y)
    with open(os.path.join(OUT, "clip_b32_paths.txt"), "w", encoding="utf-8") as f:
        for rec in ds.video_list:
            f.write(rec.path + "\n")
    print("features", X.shape, "labels", y.shape, "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
