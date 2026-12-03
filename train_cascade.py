"""任务二 · 级联版：热图 + 「面积」读出 + 重量喂给总量头。

和 train.py / train_cls.py 的区别，只有三处，其余全部复用：

1. 读出：1x1 conv 得到每类一张 7x7 热图后，
       peak = 空间最大激活        （"有没有这个食材"）
       area = sum(sigmoid(logit)) （"这个食材占了多少格"——你原来的直觉）
   分类用 peak（与原版一致，保证可比）；
   估重用  base = head_w(全局特征) + wa * log1p(area) + wb * peak
       其中 wa / wb 是**每个类各自的标量**，初始化为 0 —— 也就是起点与
       原版逐位相同，训练中由梯度决定要不要相信"面积"。
2. 级联：总量头吃 [全局特征, 类别概率, 预测重量]，即 end-to-end 的
       "先认菜、再估重、最后算总账"，而不是只吃图像。
3. 输出写 runs_cascade/，不碰 runs/ 与 runs_cls/。

判据（跑之前写死）：
    wMAE(all) 从 28.6 g 降到 26 g 以下，且 val F1@0.5 不低于 0.33；
    否则说明 512 维特征里确实没有尺度信息，面积读出也救不回来。

用法：
    python train_cascade.py --unfreeze l4 --epochs 15 --tag area_l4
    python train_cascade.py --unfreeze l4 --epochs 15 --tag area_nocasc --no-cascade
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import models

from metrics import denorm, micro_f1, mse_report
from prepare import (DATA_ROOT, FoodDataset, build_vocab, compute_stats,
                     load_records, norm)

EPOCHS = 15
BATCH = 32
LR = 3e-4
LR_BACKBONE = 3e-5
WD = 1e-4
PATIENCE = 8
LAMBDA_W = 0.5          # 估重 loss 权重
LAMBDA_T = 1.0          # 总量 loss 权重
LAMBDA_A = 0.0          # Atwater 一致性（默认关，--atwater 打开）
OUT_DIR = Path("runs_cascade")
VOCAB_REF = Path("runs/F1_e40/vocab.json")


# ---------------------------------------------------------------- 数据
def build_loaders(vocab, stats, batch_size=BATCH, num_workers=4, limit=0):
    lds = {}
    for split in ("train", "val", "test"):
        ds = FoodDataset(split, vocab, stats, root=DATA_ROOT, train_aug=(split == "train"))
        if limit:
            ds = Subset(ds, list(range(min(limit, len(ds)))))
        lds[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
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
class CascadeNet(nn.Module):
    """resnet18 -> 7x7 特征 -> 每类热图 -> (peak 分类, peak+area 估重) -> 总量。"""

    def __init__(self, num_classes, pos_weight=None, pretrained=True,
                 unfreeze="none", cascade=True):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])   # [B,512,7,7]
        for p in self.backbone.parameters():
            p.requires_grad = False
        # 索引：4 layer1 / 5 layer2 / 6 layer3 / 7 layer4
        for idx in {"l4": (7,), "l34": (6, 7), "all": (4, 5, 6, 7)}.get(unfreeze, ()):
            for p in self.backbone[idx].parameters():
                p.requires_grad = True

        self.num_classes = num_classes
        self.cascade = cascade

        self.cam = nn.Conv2d(512, num_classes, 1)          # 每类一张热图
        nn.init.normal_(self.cam.weight, std=0.01)
        nn.init.zeros_(self.cam.bias)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_w = nn.Linear(512, num_classes)           # 原版：全局特征直接回归
        self.wa = nn.Parameter(torch.zeros(num_classes))    # log1p(面积) 的每类斜率
        self.wb = nn.Parameter(torch.zeros(num_classes))    # peak 的每类斜率

        t_in = 512 + num_classes * 2 if cascade else 512
        self.head_t = nn.Sequential(nn.Linear(t_in, 256), nn.GELU(),
                                    nn.Dropout(0.1), nn.Linear(256, 5))

        if pos_weight is None:
            pos_weight = torch.ones(num_classes)
        self.register_buffer("pos_weight", pos_weight)

    # 主干冻结时，BN 的 running stats 也不能被 train() 改掉
    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        f = self.backbone(x)                                   # [B,512,7,7]
        logits = self.cam(f)                                   # [B,C,7,7]
        peak = logits.flatten(2).amax(dim=-1)                  # [B,C] 强度
        area = torch.sigmoid(logits).sum(dim=(2, 3))           # [B,C] 面积（可微）
        fg = self.pool(f).flatten(1)                           # [B,512]

        w = self.head_w(fg) + self.wa * torch.log1p(area) + self.wb * peak
        # 重量用 log1p 空间，w 即 log(1+g)；还原时 expm1

        if self.cascade:
            probs = torch.sigmoid(peak)
            t_in = torch.cat([fg, probs, w / 8.0], dim=-1)     # log1p 最大约 8
        else:
            t_in = fg
        return {"logits": peak, "w": w, "area": area, "totals": self.head_t(t_in)}


# ---------------------------------------------------------------- 训练
def compute_loss(out, batch, pos_weight, stats, lambda_a=LAMBDA_A):
    labels = batch["labels"]
    loss_c = F.binary_cross_entropy_with_logits(out["logits"], labels, pos_weight=pos_weight)

    err = F.smooth_l1_loss(out["w"], batch["weights"], reduction="none", beta=1.0)
    loss_w = (err * labels).sum() / labels.sum().clamp(min=1.0)

    loss_t = F.smooth_l1_loss(out["totals"], batch["totals"], beta=2.0)

    total = loss_c + LAMBDA_W * loss_w + LAMBDA_T * loss_t

    loss_a = torch.zeros((), device=labels.device)
    if lambda_a > 0:
        # Atwater 一致性：kcal 应约等于 4*蛋白 + 4*碳水 + 9*脂肪（可微，真的参与训练）
        mean = torch.tensor(stats["mean"], dtype=torch.float32, device=labels.device)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=labels.device)
        raw = out["totals"] * std + mean
        kcal = raw[:, 1].clamp(min=1.0)
        protein, fat, carb = (raw[:, 2].clamp(min=0.0), raw[:, 3].clamp(min=0.0),
                              raw[:, 4].clamp(min=0.0))
        loss_a = lambda_a * ((kcal - (4 * protein + 4 * carb + 9 * fat)).abs() / kcal).mean()
        total = total + loss_a

    return total, {"cls": loss_c.item(), "w": loss_w.item(), "t": loss_t.item(),
                   "a": float(loss_a.item())}


def train_one_epoch(model, loader, optimizer, device, stats):
    model.train()
    sums = {"cls": 0.0, "w": 0.0, "t": 0.0, "a": 0.0}
    n = 0
    for batch in loader:
        x = batch["pixel"].to(device, non_blocking=True)
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        out = model(x)
        loss, parts = compute_loss(out, batch, model.pos_weight, stats)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        b = x.size(0)
        for k in sums:
            sums[k] += parts[k] * b
        n += b
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, stats, device, thr=0.5):
    """返回 F1 / 重量 MAE / 总量 MSE，以及阀值扫描要用的概率矩阵。"""
    model.eval()
    P, Y = [], []
    pred_raw, true_raw = [], []
    w_abs, w_abs_hit = [], []
    for batch in loader:
        x = batch["pixel"].to(device, non_blocking=True)
        out = model(x)
        probs = torch.sigmoid(out["logits"])
        P.append(probs.float().cpu())
        Y.append(batch["labels"])

        pred_raw.append(denorm(out["totals"].cpu().numpy(), stats))
        true_raw.append(batch["totals_raw"].numpy())

        w_pred = torch.expm1(out["w"].cpu()).clamp(min=0.0)     # 克
        w_true = torch.expm1(batch["weights"]).clamp(min=0.0)
        mask = batch["labels"] > 0
        w_abs.append((w_pred - w_true).abs()[mask])
        hit = mask & (probs.cpu() > thr)
        w_abs_hit.append((w_pred - w_true).abs()[hit])

    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    f1 = f1_at(P, Y, thr)
    rep = mse_report(np.concatenate(pred_raw), np.concatenate(true_raw))
    w_mae = float(torch.cat(w_abs).mean())
    w_mae_hit = float(torch.cat(w_abs_hit).mean()) if torch.cat(w_abs_hit).numel() else float("nan")
    return {"f1": f1, "mse": rep, "w_mae_g": round(w_mae, 2),
            "w_mae_g_hit": round(w_mae_hit, 2), "P": P, "Y": Y}


def f1_at(P, Y, thr):
    preds = [(p > thr).nonzero()[0] for p in P]
    trues = [(y > 0.5).nonzero()[0] for y in Y]
    return micro_f1([set(p.tolist()) for p in preds], [set(t.tolist()) for t in trues])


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
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["loss"] for h in history], marker="o", ms=3)
    ax[0].set_xlabel("epoch"); ax[0].set_title("total loss"); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [h["val_f1"] for h in history], marker="o", ms=3, label="F1@0.5")
    ax[1].plot(ep, [h["val_wmae"] for h in history], marker="s", ms=3, label="wMAE(g)")
    ax[1].set_xlabel("epoch"); ax[1].set_title("val F1 / 重量 MAE"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--lr-backbone", type=float, default=LR_BACKBONE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--unfreeze", choices=["none", "l4", "l34", "all"], default="none")
    ap.add_argument("--atwater", type=float, default=0.0,
                    help="Atwater 一致性 loss 权重，0 表示关闭")
    ap.add_argument("--no-cascade", dest="cascade", action="store_false",
                    help="总量头只吃图像特征（消融用）")
    ap.add_argument("--limit", type=int, default=0, help="每个 split 只用前 N 个样本（冒烟用）")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tag = a.tag or f"area_{a.unfreeze}_{datetime.now():%m%d_%H%M}"
    run_dir = OUT_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads(VOCAB_REF.read_text(encoding="utf-8")) if VOCAB_REF.exists() else build_vocab()
    stats = compute_stats()
    (run_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    (run_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    loaders = build_loaders(vocab, stats, a.batch, a.workers, a.limit)
    model = CascadeNet(vocab["num_classes"], pos_weight=compute_pos_weight(vocab),
                       unfreeze=a.unfreeze, cascade=a.cascade).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    head_ids = {id(p) for p in head}
    groups = [
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) in head_ids], "lr": a.lr},
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids],
         "lr": a.lr_backbone},
    ]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=WD)

    config = {"tag": tag, "model": "resnet18 + heatmap(peak,area) + cascade totals",
              "unfreeze": a.unfreeze, "cascade": a.cascade, "atwater": a.atwater,
              "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "lr_backbone": a.lr_backbone,
              "lambda_w": LAMBDA_W, "lambda_t": LAMBDA_T, "seed": a.seed,
              "num_classes": vocab["num_classes"], "trainable_params": n_train,
              "limit": a.limit}
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"run dir: {run_dir} | trainable {n_train:,} | cascade {a.cascade}")

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    best_path = run_dir / "best.pt"
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        parts = train_one_epoch(model, loaders["train"], optimizer, device, stats)
        ev = evaluate(model, loaders["val"], stats, device)
        sb, st = sweep_threshold(ev["P"], ev["Y"])
        row = {"epoch": ep, "loss": round(sum(parts.values()), 4), **{k: round(v, 4) for k, v in parts.items()},
               "val_f1": round(ev["f1"]["f1"], 4), "val_wmae": ev["w_mae_g"],
               "val_mse": round(ev["mse"]["mse"], 1), "thr_best": st,
               "val_f1_best": round(sb, 4), "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[{ep:2d}/{a.epochs}] loss {row['loss']:.3f} (cls {parts['cls']:.3f} "
              f"w {parts['w']:.3f} t {parts['t']:.3f}) | val F1 {row['val_f1']:.3f} "
              f"wMAE {ev['w_mae_g']:.1f}g MSE {row['val_mse']:.0f} | {row['sec']}s")

        if ev["f1"]["f1"] > best_f1:
            best_f1, best_epoch, bad = ev["f1"]["f1"], ep, 0
            save_ckpt({"state": model.state_dict(), "num_classes": vocab["num_classes"],
                       "cascade": a.cascade, "epoch": ep, "val_f1": best_f1,
                       "stats": stats}, best_path)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"早停：连续 {PATIENCE} 轮 val F1 无提升")
                break

    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    plot_history(history, run_dir / "train_curve.png")

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state"])
    ev_val = evaluate(model, loaders["val"], stats, device)
    f1_val, thr = sweep_threshold(ev_val["P"], ev_val["Y"])
    ev_test = evaluate(model, loaders["test"], stats, device, thr=thr)
    ev_test5 = evaluate(model, loaders["test"], stats, device, thr=0.5)

    print(f"\nbest epoch {ckpt['epoch']} (val F1@0.5 {ckpt['val_f1']:.4f})")
    print(f"val sweep -> thr {thr:.2f} F1 {f1_val:.4f} | val wMAE {ev_val['w_mae_g']:.1f}g")
    print(f"TEST @0.50: F1 {ev_test5['f1']['f1']:.4f} wMAE {ev_test5['w_mae_g']:.1f}g "
          f"MSE {ev_test5['mse']['mse']:.1f}")
    print(f"TEST @{thr:.2f}: F1 {ev_test['f1']['f1']:.4f} P {ev_test['f1']['p']:.4f} "
          f"R {ev_test['f1']['r']:.4f} wMAE {ev_test['w_mae_g']:.1f}g "
          f"(hit {ev_test['w_mae_g_hit']:.1f}g) MSE {ev_test['mse']['mse']:.1f}")
    print("per-field MSE:", ev_test["mse"]["per_field"])

    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "best_epoch": ckpt["epoch"], "thr": thr,
                   "val": {"f1": f1_val, "w_mae_g": ev_val["w_mae_g"]},
                   "test@0.5": {"f1": ev_test5["f1"], "w_mae_g": ev_test5["w_mae_g"],
                                "mse": ev_test5["mse"]},
                   "test@thr": {"f1": ev_test["f1"], "w_mae_g": ev_test["w_mae_g"],
                                "w_mae_g_hit": ev_test["w_mae_g_hit"], "mse": ev_test["mse"]}},
                  f, ensure_ascii=False, indent=2)
    print(f"saved {run_dir/'result.json'}")


if __name__ == "__main__":
    main()
