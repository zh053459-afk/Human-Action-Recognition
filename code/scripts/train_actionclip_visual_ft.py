"""One-epoch ActionCLIP-style fine-tuning of the last two CLIP image-encoder blocks (CPU).

Video embedding: meanP over the 8 frame embeddings, L2-normalised (as in ActionCLIP).
Objective: cross-entropy over the 11 classes on logit_scale * cosine(video, prompt text), per prompt, averaged.
Trainable: last 2 visual Transformer blocks, ln_post, visual projection (about 14M parameters).
Frozen: patch/positional embeddings, first 10 visual blocks, and the whole text encoder (text embeddings precomputed).
Same 70/30 split as train_heads.py. One epoch, fixed settings, test metrics computed once before and once after.
"""
import csv, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # project folder
ACTIONCLIP = str(ROOT / "code" / "ActionCLIP_official_modified")
P1 = str(ROOT)
sys.path.insert(0, ACTIONCLIP)
os.chdir(ROOT)  # list and config paths are relative to the project folder
import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from utils.Text_Prompt import text_prompt

SEED, BATCH, LR, WD, EPOCHS = 1024, 16, 1e-5, 1e-4, 1
CLASSES = ["Drink", "Jump", "Pick", "Pour", "Push", "Run", "Sit", "Stand", "Turn", "Walk", "Wave"]
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count())


def load_split():
    rows = list(csv.DictReader(open(os.path.join(P1, "results", "split_indices.csv"), encoding="utf-8")))
    tr = np.array([int(r["index"]) for r in rows if r["split"] == "train"])
    te = np.array([int(r["index"]) for r in rows if r["split"] == "test"])
    return tr, te


def main():
    t0 = time.time()
    paths = [l.strip() for l in open(os.path.join(P1, "features", "clip_b32_paths.txt"), encoding="utf-8") if l.strip()]
    Y = np.load(os.path.join(P1, "features", "clip_b32_labels.npy")).astype(np.int64)
    tr_idx, te_idx = load_split()
    model, _ = clip.load("ViT-B/32", device="cpu", jit=False)
    from torchvision import transforms
    preprocess = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                     transforms.CenterCrop(224), transforms.ToTensor(),
                                     transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
    model = model.float()
    scale = float(model.logit_scale.exp())

    class _D:
        classes = list(enumerate(CLASSES))
    tokens, num_aug, _ = text_prompt(_D())
    with torch.no_grad():
        T = F.normalize(model.encode_text(tokens).float(), dim=-1).view(num_aug, len(CLASSES), -1)

    for prm in model.parameters():
        prm.requires_grad = False
    V = model.visual
    train_blocks = list(V.transformer.resblocks[-2:])
    frozen_blocks = list(V.transformer.resblocks[:-2])
    trainable = []
    for blk in train_blocks:
        trainable += list(blk.parameters())
    trainable += list(V.ln_post.parameters()) + [V.proj]
    V.proj.requires_grad = True
    for prm in trainable:
        prm.requires_grad = True
    print("trainable visual parameters:", sum(p.numel() for p in trainable), flush=True)

    def load_clip_frames(i):
        folder = paths[i]
        imgs = [preprocess(Image.open(os.path.join(folder, f"img_{k:05d}.jpg")).convert("RGB")) for k in range(1, 9)]
        return torch.stack(imgs)  # (8, 3, 224, 224)

    def embed(batch_idx, grad):
        x = torch.stack([load_clip_frames(i) for i in batch_idx]).view(-1, 3, 224, 224)
        with torch.no_grad():
            h = V.conv1(x).reshape(x.shape[0], V.conv1.out_channels, -1).permute(0, 2, 1)
            h = torch.cat([V.class_embedding.to(h.dtype) + torch.zeros(h.shape[0], 1, h.shape[-1]), h], dim=1)
            h = V.ln_pre(h + V.positional_embedding)
            h = h.permute(1, 0, 2)
            for blk in frozen_blocks:
                h = blk(h)
        if grad:
            for blk in train_blocks:
                h = blk(h)
        else:
            with torch.no_grad():
                for blk in train_blocks:
                    h = blk(h)
        h = h.permute(1, 0, 2)
        h = V.ln_post(h[:, 0, :]) @ V.proj
        h = h.view(len(batch_idx), 8, -1).mean(dim=1)
        return F.normalize(h, dim=-1)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        probs = []
        for b in range(0, len(idx), BATCH):
            v = embed(idx[b:b + BATCH], grad=False)
            logits = scale * torch.einsum("nd,pcd->npc", v, T)
            probs.append(logits.softmax(dim=-1).mean(dim=1).numpy())
        prob = np.concatenate(probs)
        y = Y[idx]
        pred = prob.argmax(axis=1)
        top5 = np.argsort(-prob, axis=1)[:, :5]
        return {"top1_acc": float(accuracy_score(y, pred) * 100),
                "top5_acc": float(np.mean([t in row for t, row in zip(y, top5)]) * 100),
                "macro_f1": float(f1_score(y, pred, average="macro") * 100),
                "num_test": int(len(y))}

    base = evaluate(te_idx)
    print("before fine-tuning (test):", json.dumps(base), round(time.time() - t0), "s", flush=True)

    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WD)
    rng = np.random.default_rng(SEED)
    log = []
    step = 0
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr_idx)
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            v = embed(idx, grad=True)
            logits = scale * torch.einsum("nd,pcd->npc", v, T)
            n = logits.shape[0]
            targets = torch.from_numpy(Y[idx]).unsqueeze(1).expand(n, num_aug).reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, len(CLASSES)), targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            log.append((ep + 1, step, float(loss)))
            print(f"epoch {ep + 1} step {step} loss {float(loss):.4f} elapsed {round(time.time() - t0)} s", flush=True)
    after = evaluate(te_idx)
    print("after fine-tuning (test):", json.dumps(after), flush=True)
    with open(os.path.join(P1, "results", "actionclip_visual_ft_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "loss"])
        w.writerows(log)
    with open(os.path.join(P1, "results", "actionclip_visual_ft_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"epochs": EPOCHS, "batch_clips": BATCH, "lr": LR, "weight_decay": WD,
                    "trainable": "last 2 visual blocks, ln_post, proj",
                    "train_clips": int(len(tr_idx)), "test_clips": int(len(te_idx)),
                    "before": base, "after": after, "seconds": round(time.time() - t0, 1)}, f, indent=2)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()


