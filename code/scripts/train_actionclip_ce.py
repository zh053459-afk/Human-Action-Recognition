"""Small ActionCLIP-style training run on CPU (report Section 6.7.1).

Objective (as in ActionCLIP's video-text matching):
  logits[n, p, c] = logit_scale * cos(video_n, text_{p,c})   p = 16 prompt templates, c = 11 classes
  loss = cross-entropy over the 11 classes, for every prompt, averaged over prompts.
Evaluation uses the same meanP protocol as the zero-shot run (softmax per prompt, mean over prompts).

Trainable: the last CLIP text Transformer block, the final LayerNorm and the text projection.
Frozen: the whole image encoder (its frame embeddings are cached in features/) and all other text layers.
This is a reduced version of ActionCLIP fine-tuning: the video side is not updated.

Protocol: same 70/30 stratified test split as train_heads.py (split_indices.csv). Hyperparameters are
fixed before running and are not tuned on the test set. Test metrics are logged after each epoch, and
the final epoch is reported.
"""
import csv
import json
import os
import sys
import time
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
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from utils.Text_Prompt import text_prompt

SEED = 1024
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]
EPOCHS = 3
BATCH = 64
LR = 1e-5
WEIGHT_DECAY = 1e-4

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count())


def load_split():
    rows = list(csv.DictReader(open(os.path.join(RES, "split_indices.csv"), encoding="utf-8")))
    tr = np.array([int(r["index"]) for r in rows if r["split"] == "train"])
    te = np.array([int(r["index"]) for r in rows if r["split"] == "test"])
    va = np.array([int(r["index"]) for r in rows if r["split"] == "val"])
    return tr, va, te


def main():
    t0 = time.time()
    X = np.load(os.path.join(P1, "features", "clip_b32_frames.npy")).astype(np.float32)  # (N, 8, 512)
    Y = np.load(os.path.join(P1, "features", "clip_b32_labels.npy")).astype(np.int64)
    tr_idx, va_idx, te_idx = load_split()
    print(f"train clips {len(tr_idx)}  test clips {len(te_idx)}", flush=True)

    V = F.normalize(torch.from_numpy(X).mean(dim=1), dim=-1)  # meanP video embedding, frozen
    Yt = torch.from_numpy(Y)

    model, _ = clip.load("ViT-B/32", device="cpu", jit=False)
    model = model.float().eval()
    for prm in model.parameters():
        prm.requires_grad = False

    class _D:
        classes = list(enumerate(CLASSES))

    tokens, num_aug, _ = text_prompt(_D())  # (num_aug * 11, 77)
    eot = tokens.argmax(dim=-1)
    scale = float(model.logit_scale.exp())

    # Run the frozen lower blocks once and cache their output for the prompts.
    with torch.no_grad():
        x = model.token_embedding(tokens) + model.positional_embedding
        x = x.permute(1, 0, 2)  # LND
        for blk in model.transformer.resblocks[:-1]:
            x = blk(x)
        cache = x.detach()

    last = model.transformer.resblocks[-1]
    trainable = list(last.parameters()) + list(model.ln_final.parameters())
    model.text_projection.requires_grad = True
    trainable.append(model.text_projection)
    for prm in trainable:
        prm.requires_grad = True
    n_train = sum(p.numel() for p in trainable)
    print(f"trainable text parameters: {n_train:,}", flush=True)

    def encode_prompts():
        h = last(cache).permute(1, 0, 2)
        h = model.ln_final(h)
        h = h[torch.arange(h.shape[0]), eot] @ model.text_projection
        return F.normalize(h, dim=-1).view(num_aug, len(CLASSES), -1)  # (16, 11, 512)

    def evaluate(idx):
        with torch.no_grad():
            T = encode_prompts()
            logits = scale * torch.einsum("nd,pcd->npc", V[idx], T)
            prob = logits.softmax(dim=-1).mean(dim=1).numpy()
        y = Y[idx]
        pred = prob.argmax(axis=1)
        top5 = np.argsort(-prob, axis=1)[:, :5]
        return {
            "top1_acc": float(accuracy_score(y, pred) * 100),
            "top5_acc": float(np.mean([t in row for t, row in zip(y, top5)]) * 100),
            "macro_f1": float(f1_score(y, pred, average="macro") * 100),
            "weighted_f1": float(f1_score(y, pred, average="weighted") * 100),
            "num_test": int(len(y)),
        }

    def val_loss():
        with torch.no_grad():
            logits = scale * torch.einsum("nd,pcd->npc", V[va_idx], encode_prompts())
            targets = Yt[va_idx].unsqueeze(1).expand(len(va_idx), num_aug).reshape(-1)
            acc = (logits.softmax(-1).mean(1).argmax(1) == Yt[va_idx]).float().mean() * 100
            return float(F.cross_entropy(logits.reshape(-1, len(CLASSES)), targets)), float(acc)

    # The validation clips are only monitored; they do not change the training.
    val_rows = [(0, 0) + val_loss()]

    history = {"epoch_0_zero_shot": evaluate(te_idx)}
    print("zero-shot (epoch 0) test:", json.dumps(history["epoch_0_zero_shot"]), flush=True)

    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)
    log_rows = []
    step = 0
    for ep in range(1, EPOCHS + 1):
        perm = rng.permutation(tr_idx)
        losses = []
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            T = encode_prompts()
            logits = scale * torch.einsum("nd,pcd->npc", V[idx], T)  # (n, 16, 11)
            n = logits.shape[0]
            targets = Yt[idx].unsqueeze(1).expand(n, num_aug).reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, len(CLASSES)), targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            losses.append(float(loss))
            log_rows.append((ep, step, float(loss)))
            if step % 10 == 0 or b + BATCH >= len(perm):
                val_rows.append((ep, step) + val_loss())
            print(f"epoch {ep}/{EPOCHS}  step {step:4d}  batch {b // BATCH + 1:3d}  loss {float(loss):.4f}", flush=True)
        test_m = evaluate(te_idx)
        history[f"epoch_{ep}"] = test_m
        print(f"epoch {ep} mean train loss {np.mean(losses):.4f} | test top1 {test_m['top1_acc']:.2f} "
              f"top5 {test_m['top5_acc']:.2f} macroF1 {test_m['macro_f1']:.2f}", flush=True)

    with open(os.path.join(RES, "actionclip_ce_train_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "loss"])
        w.writerows(log_rows)
    with open(os.path.join(RES, "actionclip_ce_val_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "val_loss", "val_top1"])
        w.writerows(val_rows)
    out = {
        "objective": "cross-entropy over 11 classes on logit_scale * cosine(video, prompt text), per prompt",
        "trainable": "last text Transformer block, ln_final, text_projection (video side frozen, cached)",
        "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
        "train_clips": int(len(tr_idx)), "test_clips": int(len(te_idx)),
        "trainable_params": int(n_train), "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    with open(os.path.join(RES, "actionclip_ce_train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("done in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
