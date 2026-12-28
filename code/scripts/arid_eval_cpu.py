"""CPU zero-shot evaluation of ActionCLIP (official code) on ARID v1.5 clips.

Adapted from ActionCLIP/test.py:
- no CUDA calls, no DataParallel, runs on CPU
- no wandb (metrics are written to files instead)
- yaml.safe_load (PyYAML >= 6 requires an explicit loader)
- additionally stores per-clip predictions and computes metrics
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project folder
ACTIONCLIP = str(ROOT / "code" / "ActionCLIP_official_modified")
RESULTS = str(ROOT / "results")
CFG = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else "code/configs/arid_zero_shot_cpu.yaml"
sys.path.insert(0, ACTIONCLIP)
os.chdir(ROOT)  # list and config paths are relative to the project folder

import clip
import numpy as np
import torch
import torch.nn as nn
import yaml
from dotmap import DotMap
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from datasets import Action_DATASETS
from modules.Visual_Prompt import visual_prompt
from utils.Augmentation import get_augmentation
from utils.Text_Prompt import text_prompt


class TextCLIP(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, text):
        return self.model.encode_text(text)


class ImageCLIP(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_image(image)


def main(cfg_path):
    os.makedirs(RESULTS, exist_ok=True)
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = DotMap(yaml.safe_load(f))
    device = "cpu"
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(config.seed)

    model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False,
                                       tsm=config.network.tsm,
                                       T=config.data.num_segments,
                                       dropout=config.network.drop_out,
                                       emb_dropout=config.network.emb_dropout)
    model = model.float().eval()
    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict,
                                 config.data.num_segments).float().eval()
    model_text, model_image = TextCLIP(model), ImageCLIP(model)

    transform_val = get_augmentation(False, config)
    val_data = Action_DATASETS(config.data.val_list, config.data.label_list,
                               num_segments=config.data.num_segments,
                               image_tmpl=config.data.image_tmpl,
                               transform=transform_val, random_shift=config.random_shift)
    loader = DataLoader(val_data, batch_size=config.data.batch_size,
                        num_workers=config.data.workers, shuffle=False, drop_last=False)

    classes, num_text_aug, _ = text_prompt(val_data)
    class_names = [c[1] for c in val_data.classes]

    with torch.no_grad():
        text_features = model_text(classes.to(device)).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    all_true, all_top5, all_pred = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for image, class_id in tqdm(loader):
            image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            b, t, c, h, w = image.size()
            img_feat = model_image(image.view(-1, c, h, w).to(device)).float().view(b, t, -1)
            img_feat = fusion_model(img_feat)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            sim = (100.0 * img_feat @ text_features.T).view(b, num_text_aug, -1).softmax(dim=-1)
            sim = sim.mean(dim=1)
            top5 = sim.topk(5, dim=-1).indices
            all_pred.extend(sim.argmax(dim=-1).tolist())
            all_top5.extend(top5.tolist())
            all_true.extend(class_id.tolist())
    elapsed = time.time() - t0

    y = np.array(all_true)
    p = np.array(all_pred)
    top5_hit = np.array([yy in tt for yy, tt in zip(all_true, all_top5)])
    metrics = {
        "config": cfg_path,
        "arch": config.network.arch,
        "sim_header": config.network.sim_header,
        "num_segments": config.data.num_segments,
        "num_clips": int(len(y)),
        "top1_acc": float(accuracy_score(y, p) * 100),
        "top5_acc": float(top5_hit.mean() * 100),
        "macro_f1": float(f1_score(y, p, average="macro") * 100),
        "weighted_f1": float(f1_score(y, p, average="weighted") * 100),
        "eval_seconds": round(elapsed, 1),
    }
    with open(os.path.join(RESULTS, "arid_zero_shot_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(RESULTS, "arid_zero_shot_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_index", "true_label", "pred_label", "true_name", "pred_name"])
        for i, (yt, yp) in enumerate(zip(y, p)):
            w.writerow([i, yt, yp, class_names[yt], class_names[yp]])
    cm = confusion_matrix(y, p, labels=list(range(len(class_names))))
    np.savetxt(os.path.join(RESULTS, "arid_zero_shot_confusion.csv"), cm, fmt="%d", delimiter=",")
    report = classification_report(y, p, labels=list(range(len(class_names))),
                                   target_names=class_names, digits=4, zero_division=0)
    with open(os.path.join(RESULTS, "arid_zero_shot_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    print(json.dumps(metrics, indent=2))
    print(report)


if __name__ == "__main__":
    main(CFG)
