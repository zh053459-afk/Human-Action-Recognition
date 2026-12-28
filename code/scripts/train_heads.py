"""Extension to ActionCLIP: train small heads on cached frozen CLIP features.

Protocol (no test-set tuning):
  - Seeded stratified split of the labelled clips: 70% train / 30% test.
  - 10% of the train split is held out as validation for early stopping.
  - All methods are evaluated once on the same test clips.

Methods:
  A. Zero-shot ActionCLIP meanP baseline (16 prompts, no training)            [reference]
  B. Logistic regression on mean-pooled frame embeddings (random init)         [trained]
  C. Linear head initialised from CLIP text embeddings, mean pooling           [trained, ActionCLIP-style init]
  D. Linear head initialised from text, learned attention pooling over frames  [proposed extension]
"""
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project folder
ACTIONCLIP = str(ROOT / "code" / "ActionCLIP_official_modified")
P1 = str(ROOT)
RES = os.path.join(P1, "results")
sys.path.insert(0, ACTIONCLIP)
os.chdir(ROOT)  # list and config paths are relative to the project folder

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from utils.Text_Prompt import text_prompt
from datasets import Action_DATASETS  # noqa: F401  (ensures ActionCLIP deps import cleanly)

SEED = 1024
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count())


def metrics(y, pred, top5=None):
    out = {
        "top1_acc": float(accuracy_score(y, pred) * 100),
        "macro_f1": float(f1_score(y, pred, average="macro") * 100),
        "weighted_f1": float(f1_score(y, pred, average="weighted") * 100),
        "num_test": int(len(y)),
    }
    if top5 is not None:
        out["top5_acc"] = float(np.mean([t in row for t, row in zip(y, top5)]) * 100)
    return out


def text_features():
    """Per-prompt class text embeddings, shape (16, 11, 512), L2-normalised."""
    model, _ = clip.load("ViT-B/32", device="cpu", jit=False)
    model = model.float().eval()

    class _D:  # minimal object exposing .classes like Action_DATASETS
        classes = list(enumerate(CLASSES))

    classes, num_aug, _ = text_prompt(_D())
    with torch.no_grad():
        t = model.encode_text(classes).float()
    t = t.view(num_aug, len(CLASSES), -1)
    return F.normalize(t, dim=-1)


def zero_shot_meanP(X, T):
    """ActionCLIP meanP zero-shot: mean frame embedding, softmax over classes per prompt, averaged."""
    v = F.normalize(torch.from_numpy(X).mean(dim=1), dim=-1)  # (n, 512)
    logits = 100.0 * torch.einsum("nd,pcd->npc", v, T)  # (n, 16, 11)
    prob = logits.softmax(dim=-1).mean(dim=1)
    return prob.numpy()


class Head(nn.Module):
    def __init__(self, T_mean, temporal):
        super().__init__()
        self.temporal = temporal
        self.fc = nn.Linear(512, len(CLASSES))
        with torch.no_grad():
            self.fc.weight.copy_(T_mean * 100.0)  # scale so logits match CLIP's 100x similarity
            self.fc.bias.zero_()
        if temporal:
            self.attn = nn.Linear(512, 1)
            nn.init.zeros_(self.attn.weight)
            nn.init.zeros_(self.attn.bias)

    def forward(self, x):  # x: (b, 8, 512) raw features
        x = F.normalize(x, dim=-1)
        if self.temporal:
            w = self.attn(x).softmax(dim=1)  # (b, 8, 1)
            v = (w * x).sum(dim=1)
        else:
            v = x.mean(dim=1)
        return self.fc(F.normalize(v, dim=-1))


def train_head(model, Xtr, ytr, Xva, yva, epochs=40, lr=1e-3, wd=1e-4, bs=64):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva)
    best, best_state, bad = -1, None, 0
    curve = []  # (epoch, mean train loss, validation loss, validation top-1)
    yva_t = torch.from_numpy(yva)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            out_va = model(Xva_t)
            va = (out_va.argmax(-1).numpy() == yva).mean()
        curve.append((ep + 1, total / len(perm), float(F.cross_entropy(out_va, yva_t)), float(va * 100)))
        if va > best:
            best, best_state, bad = va, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    return model, float(best * 100), ep + 1, curve


def main():
    X = np.load(os.path.join(P1, "features", "clip_b32_frames.npy"))
    y = np.load(os.path.join(P1, "features", "clip_b32_labels.npy"))
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    tr_idx, va_idx = train_test_split(tr_idx, test_size=0.10, stratify=y[tr_idx], random_state=SEED)
    with open(os.path.join(RES, "split_indices.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "split"])
        for name, arr in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
            for i in arr:
                w.writerow([int(i), name])

    T = text_features()  # (16, 11, 512)
    T_mean = F.normalize(T.mean(dim=0), dim=-1)  # (11, 512)
    results, preds = {}, {}

    # A. zero-shot reference on the same test clips
    pA = zero_shot_meanP(X[te_idx], T)
    results["A_zero_shot_meanP"] = metrics(y[te_idx], pA.argmax(1), np.argsort(-pA, 1)[:, :5])
    preds["A"] = pA.argmax(1)

    # B. logistic regression on mean-pooled normalised features
    Vtr = F.normalize(torch.from_numpy(X[tr_idx]).mean(1), dim=-1).numpy()
    Vte = F.normalize(torch.from_numpy(X[te_idx]).mean(1), dim=-1).numpy()
    # multinomial logistic regression trained in torch (random init, no text prior)
    torch.manual_seed(SEED)
    lin = nn.Linear(512, len(CLASSES))
    opt_b = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    xb, yb = torch.from_numpy(Vtr), torch.from_numpy(y[tr_idx])
    for _ in range(300):
        loss_b = F.cross_entropy(lin(xb), yb)
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()
    with torch.no_grad():
        full = lin(torch.from_numpy(Vte)).softmax(-1).numpy()
    results["B_logreg_meanP_random_init"] = metrics(y[te_idx], full.argmax(1), np.argsort(-full, 1)[:, :5])
    preds["B"] = full.argmax(1)

    # C and D: heads trained with the same recipe, differing only in pooling
    yield_info = {}
    curves = []
    for key, temporal in [("C_linear_text_init_meanP", False), ("D_linear_text_init_attention_pool", True)]:
        torch.manual_seed(SEED)
        head = Head(T_mean, temporal)
        head, best_val, epochs_run, curve = train_head(
            head, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx])
        curves += [(key[0],) + row for row in curve]
        head.eval()
        with torch.no_grad():
            logits = head(torch.from_numpy(X[te_idx])).numpy()
        m = metrics(y[te_idx], logits.argmax(1), np.argsort(-logits, 1)[:, :5])
        m["best_val_acc"] = best_val
        m["epochs_run"] = epochs_run
        results[key] = m
        preds[key[0]] = logits.argmax(1)
        yield_info[key] = head

    with open(os.path.join(RES, "extension_heads_curves.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["head", "epoch", "train_loss", "val_loss", "val_top1"])
        w.writerows(curves)

    # per-class report for the proposed method (D)
    rep = classification_report(y[te_idx], preds["D"], target_names=CLASSES, digits=4, zero_division=0)
    with open(os.path.join(RES, "extension_D_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    np.savetxt(os.path.join(RES, "extension_D_confusion.csv"),
               confusion_matrix(y[te_idx], preds["D"], labels=list(range(len(CLASSES)))), fmt="%d", delimiter=",")
    with open(os.path.join(RES, "extension_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"split": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx))},
                   "seed": SEED, "results": results}, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
