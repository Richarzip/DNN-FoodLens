"""任务二 · 纯多标签分类消融：冻结 resnet18 + 1x1 conv（每类一张 7x7 热图）。

与 train.py 的区别只有三点：
  1. 读出方式：不是全局平均池化，而是 conv1x1 -> [B,156,7,7] -> 空间 max；
  2. 只算分类 loss，不训练 head_w / head_t；
  3. 结果写 runs_cls/，不碰 runs/ 与 runs.csv。

数据管道（prepare.py）与指标（metrics.py）完全复用，保证口径一致。
用法：
    python train_cls.py --epochs 30 --tag cls_heatmap
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models

from metrics import micro_f1
from prepare import (DATA_ROOT, FoodDataset, build_vocab, compute_stats,
                     load_records, norm)

EPOCHS = 30
BATCH = 32
LR = 3e-4
WD = 1e-4
PATIENCE = 8
OUT_DIR = Path("runs_cls")
VOCAB_REF = Path("runs/F1_e40/vocab.json")   # 与主实验共用同一份类表


# ---------------------------------------------------------------- 数据
def build_loaders(vocab, stats, batch_size=BATCH, num_workers=4):
    ds = {s: FoodDataset(s, vocab, stats, root=DATA_ROOT, train_aug=(s == "train"))
          for s in ("train", "val", "test")}
    lds = {}
    for s, d in ds.items():
        lds[s] = DataLoader(d, batch_size=batch_size, shuffle=(s == "train"),
                            num_workers=num_workers, pin_memory=True, drop_last=False)
    return lds


def compute_pos_weight(vocab):
    """每类正样本权重 (N-pos)/pos，夹到 [1,20]，与 train.py 同口径。"""
    recs = load_records("train")
    pos = torch.zeros(vocab["num_classes"])
    for r in recs:
        for it in r["target"]["items"]:
            idx = vocab["name_to_id"].get(norm(it["name"]))
            if idx is not None:
                pos[idx] += 1
    return ((len(recs) - pos) / pos.clamp(min=1)).clamp(1, 20)


# ---------------------------------------------------------------- 模型
class HeatmapClsNet(nn.Module):
    """unfreeze: none 全冻 | l4 解冻 layer4 | l34 再解冻 layer3 | all 解冻 layer1-4。"""

    def __init__(self, num_classes, pos_weight=None, pretrained=True, unfreeze="none"):
        super().__init__()
        net = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])   # -> [B,512,7,7]
        for p in self.backbone.parameters():
            p.requires_grad = False
        # 索引：4 layer1 / 5 layer2 / 6 layer3 / 7 layer4
    def __init__(self, num_classes, pos_weight=None, pretrained=True,
                 unfreeze="none", head="heatmap"):
        super().__init__()
        net = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])   # -> [B,512,7,7]
        for p in self.backbone.parameters():
            p.requires_grad = False
        # 索引：4 layer1 / 5 layer2 / 6 layer3 / 7 layer4
        blocks = {"l4": (7,), "l34": (6, 7), "all": (4, 5, 6, 7)}.get(unfreeze, ())
        for idx in blocks:
            for p in self.backbone[idx].parameters():
                p.requires_grad = True

        self.head = head
        if head in ("heatmap", "attn"):        # 每类一张 7x7 热图，空间取 max
            self.cam = nn.Conv2d(512, num_classes, 1)
            nn.init.normal_(self.cam.weight, std=0.01)
            nn.init.zeros_(self.cam.bias)
        else:                                 # 标准对照：全局平均池化 + 全连接
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(512, num_classes)
        if head == "attn":                    # 接法A：自注意力先做全局融合，再走同一个 1x1 conv
            self.pos = nn.Parameter(torch.zeros(1, 49, 512))
            layer = nn.TransformerEncoderLayer(512, 8, 1024, dropout=0.1,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=1)

        if pos_weight is None:
            pos_weight = torch.ones(num_classes)
        self.register_buffer("pos_weight", pos_weight)

    def head_parameters(self):
        if self.head in ("heatmap", "attn"):
            return list(self.cam.parameters())
        return list(self.fc.parameters())

    def attn_parameters(self):
        """自注意力部分单独一组 lr，避免和 conv 头共用 3e-4 把特征带偏。"""
        if self.head != "attn":
            return []
        return list(self.enc.parameters()) + [self.pos]

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()          # 主干冻结，BN 统计量必须不动
        return self

    def forward(self, x):
        f = self.backbone(x)                      # [B,512,7,7]
        if self.head == "attn":
            t = f.flatten(2).transpose(1, 2) + self.pos    # [B,49,512]
            t = self.enc(t)                                # [B,49,512] 每个格子看全图
            f = t.transpose(1, 2).reshape(f.shape)         # [B,512,7,7]
        if self.head in ("heatmap", "attn"):
            return self.cam(f).flatten(2).amax(dim=-1)     # [B,156] 每类取最强位置
        return self.fc(self.pool(f).flatten(1))            # [B,156] 全连接


# ---------------------------------------------------------------- 训练/评测
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        x = batch["pixel"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=model.pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        b = x.size(0)
        total += loss.item() * b
        n += b
    return total / max(n, 1)


@torch.no_grad()
def collect_probs(model, loader, device):
    """一次前向收集概率矩阵与真值，供阈值扫描复用。"""
    model.eval()
    P, Y = [], []
    for batch in loader:
        x = batch["pixel"].to(device, non_blocking=True)
        P.append(torch.sigmoid(model(x)).float().cpu())
        Y.append(batch["labels"])
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def f1_at(P, Y, thr):
    preds = [(p > thr).nonzero()[0] for p in P]
    trues = [(y > 0.5).nonzero()[0] for y in Y]
    return micro_f1([set(p.tolist()) for p in preds],
                    [set(t.tolist()) for t in trues])


def sweep_threshold(P, Y, lo=0.30, hi=0.90, step=0.02):
    best_f1, best_t = -1.0, 0.5
    for t in np.arange(lo, hi + 1e-9, step):
        f1 = f1_at(P, Y, float(t))["f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_f1, best_t


# ---------------------------------------------------------------- 输出
def save_ckpt(payload, path):
    """临时文件 + 原子替换 + 退避重试，避开 Windows 的 WinError 1224。"""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    for i in range(6):
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
            return
        except (RuntimeError, OSError):
            time.sleep(0.3 * 2 ** i)
    raise RuntimeError(f"保存失败: {path}")


def plot_history(history, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["loss"] for h in history], marker="o", ms=3, label="train loss")
    ax[0].set_xlabel("epoch"); ax[0].set_title("BCE loss"); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [h["val_f1"] for h in history], marker="o", ms=3, label="val F1@0.5")
    ax[1].plot(ep, [h["val_f1_best"] for h in history], marker="s", ms=3,
               label="val F1@best thr")
    ax[1].set_xlabel("epoch"); ax[1].set_title("val F1"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--head", choices=["heatmap", "fc", "attn"], default="heatmap",
                    help="heatmap: 1x1 conv + 空间 max；fc: 全局平均 + 全连接；"
                         "attn: 1 层自注意力融合后再走 1x1 conv")
    ap.add_argument("--unfreeze", choices=["none", "l4", "l34", "all"], default="none")
    ap.add_argument("--lr-backbone", type=float, default=3e-5,
                    help="解冻部分的 lr，约为头部 lr 的 1/10")
    ap.add_argument("--lr-attn", type=float, default=1e-4,
                    help="attn 分支的 lr，约为 conv 头的 1/3")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tag = a.tag or f"{a.head}_{a.unfreeze}_{datetime.now():%m%d_%H%M}"
    run_dir = OUT_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # 词表：与主实验共用，保证 156 个类的顺序一致
    if VOCAB_REF.exists():
        vocab = json.loads(VOCAB_REF.read_text(encoding="utf-8"))
        vocab_src = str(VOCAB_REF)
    else:
        vocab = build_vocab()
        vocab_src = "build_vocab()"
    stats = compute_stats()
    (run_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    loaders = build_loaders(vocab, stats, a.batch, a.workers)
    pw = compute_pos_weight(vocab)
    model = HeatmapClsNet(vocab["num_classes"], pos_weight=pw,
                          unfreeze=a.unfreeze, head=a.head).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 分层学习率：解冻骨干 3e-5 / 自注意力 1e-4 / conv 头 3e-4
    head_ids = {id(p) for p in model.head_parameters()}
    attn_ids = {id(p) for p in model.attn_parameters()}
    groups = [
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) in head_ids],
         "lr": a.lr},
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) in attn_ids],
         "lr": a.lr_attn},
        {"params": [p for p in model.parameters()
                    if p.requires_grad and id(p) not in head_ids and id(p) not in attn_ids],
         "lr": a.lr_backbone},
    ]
    groups = [g for g in groups if g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=WD)

    config = {"tag": tag, "model": f"resnet18 + {a.head} head",
              "head": a.head, "unfreeze": a.unfreeze, "epochs": a.epochs,
              "batch": a.batch, "lr": a.lr, "lr_attn": a.lr_attn,
              "lr_backbone": a.lr_backbone,
              "seed": a.seed, "num_classes": vocab["num_classes"],
              "trainable_params": n_train, "vocab_source": vocab_src,
              "pos_weight_clamp": "1..20"}
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run dir: {run_dir} | classes {vocab['num_classes']} | head {a.head} | "
          f"unfreeze {a.unfreeze} | trainable {n_train:,}")

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    best_path = run_dir / "best.pt"
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, loaders["train"], optimizer, device)
        P, Y = collect_probs(model, loaders["val"], device)
        m05 = f1_at(P, Y, 0.5)
        sb, st = sweep_threshold(P, Y)
        row = {"epoch": ep, "loss": round(loss, 4),
               "val_f1": round(m05["f1"], 4), "val_p": round(m05["p"], 4),
               "val_r": round(m05["r"], 4), "thr_best": st, "val_f1_best": round(sb, 4),
               "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[{ep:2d}/{a.epochs}] loss {loss:.3f} | val F1@0.5 {m05['f1']:.3f} "
              f"(P {m05['p']:.3f} R {m05['r']:.3f}) | thr {st:.2f} -> {sb:.3f} | {row['sec']}s")

        if m05["f1"] > best_f1:
            best_f1, best_epoch, bad = m05["f1"], ep, 0
            save_ckpt({"state": model.state_dict(), "num_classes": vocab["num_classes"],
                       "tag": tag, "epoch": ep, "val_f1": best_f1}, best_path)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"早停：连续 {PATIENCE} 轮 val F1 无提升")
                break

    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_history(history, run_dir / "train_curve.png")

    # 用 best.pt 在 val 上定阈值，再在 test 上各报一次
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state"])
    Pv, Yv = collect_probs(model, loaders["val"], device)
    f1_v, thr = sweep_threshold(Pv, Yv)
    Pt, Yt = collect_probs(model, loaders["test"], device)
    m05, mt = f1_at(Pt, Yt, 0.5), f1_at(Pt, Yt, thr)
    print(f"\nbest epoch {ckpt['epoch']} (val F1@0.5 {ckpt['val_f1']:.4f})")
    print(f"val sweep -> thr {thr:.2f} F1 {f1_v:.4f}")
    print(f"TEST  @0.50: f1 {m05['f1']:.4f} p {m05['p']:.4f} r {m05['r']:.4f} "
          f"(tp {m05['tp']} fp {m05['fp']} fn {m05['fn']})")
    print(f"TEST  @{thr:.2f}: f1 {mt['f1']:.4f} p {mt['p']:.4f} r {mt['r']:.4f}")

    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "best_epoch": ckpt["epoch"], "thr": thr,
                   "test@0.5": m05, "test@thr": mt, "val@thr": f1_v},
                  f, ensure_ascii=False, indent=2)
    print(f"saved {run_dir/'result.json'}")


if __name__ == "__main__":
    main()
