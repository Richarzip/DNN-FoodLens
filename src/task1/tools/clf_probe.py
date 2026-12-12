"""A 探针：用已训好的 ViT 主干特征训练"菜名分类器"，测 top-1，并把预测类名拼到描述上测 CIDEr。

用法（在 D:\\FoodLens\\src\\task1 下）：
  python tools\\clf_probe.py --ckpt weights\\unf1_vit_transformer.pt

做什么：
  1) 用 ckpt 里的编码器对 train/val/test 提特征（均值池化 197×256 → 256），缓存在 data/food500cap/clf_feats_*.pt
  2) 只训一个 Linear(256→C) 分类头（C=类别数），报 val top-1 / top-5
  3) 用预测类名 + 现有描述拼句，报告 test 上的 BLEU-4/METEOR/ROUGE-L/CIDEr-D
  4) 同时给出"真类名"oracle 与"不拼"的基线，便于对照
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_NLTK = r"D:\FoodLens\nltk_data"
if os.path.isdir(_NLTK):
    import nltk
    if _NLTK not in nltk.data.path:
        nltk.data.path.insert(0, _NLTK)

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]          # src/task1
sys.path.insert(0, str(ROOT))

from foodlens.core import TRANSFORM, load_captioner, read   # noqa: E402
from foodlens.metrics import evaluate                        # noqa: E402

DATA = Path(r"D:\FoodLens\data\food500cap")


def class_of(image: str) -> str:
    folder = Path(image.replace("\\", "/")).parent.name
    return " ".join(folder.split("_")).lower()


def extract(model, rows, root, device, bs=64, tag="", cache_dir=DATA):
    cache = cache_dir / f"clf_feats_{tag}.pt"
    if cache.exists():
        obj = torch.load(cache, map_location="cpu", weights_only=False)
        if len(obj["labels"]) == len(rows):
            print(f"[{tag}] 复用缓存 {cache.name} ({len(rows)} 张)")
            return obj["feat"], obj["labels"]
    from PIL import Image

    feats, labels, t0 = [], [], time.time()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            imgs = [TRANSFORM(Image.open(Path(root) / r["image"]).convert("RGB")) for r in chunk]
            x = torch.stack(imgs).to(device)
            m = model.encode(x)                 # [B,N,256]
            feats.append(m.mean(1).cpu())       # 均值池化
            labels += [class_of(r["image"]) for r in chunk]
            if (i // bs) % 50 == 0:
                done = i + len(chunk)
                rate = done / max(1e-9, time.time() - t0)
                print(f"  [{tag}] {done}/{len(rows)}  {rate:.1f} img/s", flush=True)
    feat = torch.cat(feats)
    torch.save({"feat": feat, "labels": labels}, cache)
    print(f"[{tag}] 完成 {len(rows)} 张，缓存 -> {cache.name}，耗时 {(time.time()-t0)/60:.1f} min")
    return feat, labels


def train_head(feat, y, num_classes, device, epochs=100, lr=2e-3, bs=2048, wd=1e-4):
    head = nn.Sequential(nn.LayerNorm(feat.shape[1]), nn.Linear(feat.shape[1], num_classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()
    feat, y = feat.to(device), y.to(device)
    n = len(y)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        head.train()
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = lossf(head(feat[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if ep == 1 or ep % 10 == 0:
            print(f"  head ep{ep:3d}  loss {total / n:.4f}")
    return head


@torch.no_grad()
def topk(head, feat, y, ks=(1, 5)):
    head.eval()
    logits = head(feat)
    out = {}
    for k in ks:
        idx = logits.topk(k, dim=1).indices
        out[k] = float((idx == y[:, None]).any(1).float().mean())
    return out, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "weights" / "unf1_vit_transformer.pt"))
    ap.add_argument("--train", default=str(DATA / "train_split_clean.json"))
    ap.add_argument("--val", default=str(DATA / "val_clean.json"))
    ap.add_argument("--test", default=str(DATA / "test.json"))
    ap.add_argument("--root", default=str(DATA / "train"))
    ap.add_argument("--test-root", default=str(DATA / "test"))
    ap.add_argument("--preds", default=str(DATA / "preds_unf1_vit_beam3.json"),
                    help="已有描述结果（caption+references），用于拼接对照")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    device = a.device if torch.cuda.is_available() else "cpu"
    print("device:", device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model, vocab = load_captioner(ck, device=device)
    model.eval()

    train = read(a.train)
    val = read(a.val)
    test = read(a.test)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")

    f_tr, l_tr = extract(model, train, a.root, device, tag="train")
    f_va, l_va = extract(model, val, a.root, device, tag="val")
    f_te, l_te = extract(model, test, a.test_root, device, tag="test")

    classes = sorted(set(l_tr) | set(l_va) | set(l_te))
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"类别数 {len(classes)}")

    y_tr = torch.tensor([c2i[c] for c in l_tr])
    y_va = torch.tensor([c2i[c] for c in l_va])
    y_te = torch.tensor([c2i[c] for c in l_te])

    head = train_head(f_tr, y_tr, len(classes), device, epochs=a.epochs)
    d_va, _ = topk(head, f_va.to(device), y_va.to(device))
    accs, logits = topk(head, f_te.to(device), y_te.to(device), ks=(1, 5))
    print(f"val  top-1 {d_va[1]*100:.2f}%   top-5 {d_va[5]*100:.2f}%")
    print(f"test top-1 {accs[1]*100:.2f}%   top-5 {accs[5]*100:.2f}%")

    pred_idx = logits.argmax(1).cpu()
    pred_names = [classes[i] for i in pred_idx.tolist()]

    base = {r["image"]: r for r in json.loads(Path(a.preds).read_text(encoding="utf-8"))}
    rows_no, rows_pred, rows_oracle = [], [], []
    for r, name in zip(test, pred_names):
        key = r["image"]
        b = base[key]
        rows_no.append({"caption": b["caption"], "references": b["references"]})
        rows_pred.append({"caption": f"{name}, {b['caption']}", "references": b["references"]})
        rows_oracle.append({"caption": f"{class_of(key)}, {b['caption']}", "references": b["references"]})

    for tag, rows in (("不拼 (基线)", rows_no), ("预测类名", rows_pred), ("真类名 (oracle)", rows_oracle)):
        m = evaluate(rows)
        print(f"{tag:16s} BLEU-4 {m['BLEU-4']:.4f}  METEOR {m['METEOR']:.4f}  "
              f"ROUGE-L {m['ROUGE-L']:.4f}  CIDEr-D {m['CIDEr-D']:.4f}")

    bad = [(l_te[i], pred_names[i], key) for i, key in enumerate([r["image"] for r in test])
           if pred_names[i] != l_te[i]]
    print(f"错分类 {len(bad)}/{len(test)}，示例：")
    for true, pred, key in bad[:8]:
        print(f"  {key:<55s} 真 {true:<22s} 预测 {pred}")


if __name__ == "__main__":
    main()
