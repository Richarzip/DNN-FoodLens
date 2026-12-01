import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from prepare import build_vocab, compute_stats, FoodDataset, load_records, norm
import json
from pathlib import Path
from torch.utils.data import DataLoader
from metrics import micro_f1, mse_report, denorm
import math

import argparse          # 命令行参数
import csv               # 写汇总表
import subprocess        # 调用 git 取 commit hash
import datetime          # 自动生成时间戳目录名
import os                # 保存 checkpoint 时拼临时文件名
import time              # 保存失败时重试等待

import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


EPOCHS    = 20
BATCH     = 32
LR        = 3e-4
WD        = 1e-4
LAMBDA_W  = 0.5     # weights 分支权重
LAMBDA_T  = 1.0     # totals 分支权重
PATIENCE  = 8      # 早停轮数
THR = 0.60        # 初次消融为0.64
CKPT_DIR  = "checkpoint"
CKPT_PATH = Path(CKPT_DIR) / "best.pt"
LAST_PATH = Path(CKPT_DIR) / "last.pt"

def compute_weight_prior(vocab):
    """train 上每类重量的 log1p 中位数；训练集没出现过的类退回全局中位数。"""
    from collections import defaultdict
    import statistics

    per_cls = defaultdict(list)
    for rec in load_records("train"):
        for it in rec["target"]["items"]:
            per_cls[vocab["name_to_id"][norm(it["name"])]].append(math.log1p(it["weight_g"]))

    all_vals = [v for vs in per_cls.values() for v in vs]
    glob = statistics.median(all_vals)
    prior = [statistics.median(per_cls[c]) if per_cls.get(c) else glob
             for c in range(vocab["num_classes"])]
    return torch.tensor(prior, dtype=torch.float32)

class NutritionNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, pos_weight=None, unfreeze="none",
                 weight_mode="direct", detach_weight=False, w_prior=None):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2]) # 卷积最后一层作为中间特征表示
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze in ("l4", "l34", "all"):
            for p in self.backbone[7].parameters():
                p.requires_grad = True
        if unfreeze in ("l34", "all"):
            for p in self.backbone[6].parameters():
                p.requires_grad = True
        if unfreeze == "all":
            for p in self.backbone[4].parameters():
                p.requires_grad = True
            for p in self.backbone[5].parameters():
                p.requires_grad = True
        self.num_classes = num_classes
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_cls = nn.Linear(512, self.num_classes)
        self.head_w = nn.Linear(512, self.num_classes)
        self.head_t = nn.Linear(512, 5)

        self.weight_mode = weight_mode          # direct: 直接回归 log1p(g)；prior: 先验 + 残差
        self.detach_weight = detach_weight      # True: 估重梯度不回流主干
        if w_prior is None:
            w_prior = torch.zeros(num_classes)
        # persistent=False：不进 state_dict，避免老 checkpoint 加载时报缺 key；
        # 训练时单独存进 ckpt，推理时再塞回来
        self.register_buffer("w_prior", w_prior.float(), persistent=False)
        if pos_weight is None:
            pos_weight = torch.ones(num_classes)
        self.register_buffer("pos_weight", pos_weight)

    
    def train(self, mode=True):        # 这个才是永久修复，加在类里
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        f = self.backbone(x)
        f = self.pool(f).flatten(1)

        w_in = f.detach() if self.detach_weight else f     # 单向阀
        w = self.head_w(w_in)
        if self.weight_mode == "prior":
            w = w + self.w_prior                             # head 只学"相对类中位数的偏移"
        return self.head_cls(f), w, self.head_t(f)

    def compute_loss(self, out, labels, weights, totals):
        logits_cls, pred_w, pred_t = out
        loss_cls = F.binary_cross_entropy_with_logits(logits_cls, labels, pos_weight=self.pos_weight)
        err = F.smooth_l1_loss(pred_w, weights, reduction='none', beta=1.0)
        loss_w = (err * labels).sum() / labels.sum().clamp(min=1.0)
        loss_t = F.smooth_l1_loss(pred_t, totals, beta=2.0)
        loss = loss_cls + LAMBDA_W * loss_w + LAMBDA_T * loss_t
        return loss, loss_cls, loss_w, loss_t

def get_loaders(run_dir, batch_size=BATCH, num_workers=0):
    vocab = build_vocab()
    stats = compute_stats()

    ckpt_dir = Path(CKPT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    with open(run_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    train_dataset = FoodDataset('train', vocab, stats, train_aug=True)
    val_dataset = FoodDataset('val', vocab, stats)
    test_dataset = FoodDataset('test', vocab, stats)

    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=num_workers, drop_last=False, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=num_workers, drop_last=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size, shuffle=False, num_workers=num_workers,drop_last=False, pin_memory=True)

    return train_loader, val_loader, test_loader, vocab, stats

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    meter =  {"loss": 0.0, "cls": 0.0, "w": 0.0, "t": 0.0}
    n = 0
    for batch in loader:
        pixel = batch["pixel"].to(device)
        labels = batch["labels"].to(device)
        weights = batch["weights"].to(device)
        totals = batch["totals"].to(device)
        b = pixel.shape[0]

        optimizer.zero_grad(set_to_none=True)
        out = model(pixel)
        loss, lc, lw, lt = model.compute_loss(out, labels, weights, totals)

        loss.backward()
        # 原地进行梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        meter["loss"] += loss.item() * b
        meter["cls"] += lc.item() * b
        meter["w"] += lw.item() * b
        meter["t"] += lt.item() * b
        n += b

    return {k: v / n for k, v in meter.items()}

def evaluate(model, loader, vocab, stats, device, thr=THR):
    model.eval()
    pred_sets, true_sets = [], []      # 原料 id 集合
    pred_raw, true_raw = [], []        # 五个总量（原始单位）

    max_prob = 0.0
    w_err_o, w_n_o = 0.0, 0            # oracle：只在真实存在的原料上比克数
    w_err_h, w_n_h = 0.0, 0            # 端到端：预测命中且真实存在的原料

    with torch.no_grad():
        for batch in loader:
            pixel = batch["pixel"].to(device)
            labels = batch["labels"].to(device)
            gt_w = batch["weights"].to(device)          # 已是 log1p(克数)

            logits_cls, pred_w, pred_t = model(pixel)
            probs = logits_cls.sigmoid()

            # ---- 克数误差，一次性向量化算完 ----
            diff = (torch.expm1(pred_w) - torch.expm1(gt_w)).abs()   # 还原成克
            mask_true = labels > 0.5
            mask_hit = (probs > thr) & mask_true
            w_err_o += diff[mask_true].sum().item()
            w_n_o   += int(mask_true.sum())
            w_err_h += diff[mask_hit].sum().item()
            w_n_h   += int(mask_hit.sum())

            # ---- 集合型指标 ----
            for i in range(probs.shape[0]):
                ids = (probs[i] > thr).nonzero().flatten().tolist()
                pred_sets.append(set(ids))
                true_sets.append(set((labels[i] > 0.5).nonzero().flatten().tolist()))

            max_prob = max(max_prob, probs.max().item())
            pred_raw.append(denorm(pred_t.cpu().numpy(), stats))
            true_raw.append(batch["totals_raw"].numpy())

    avg_pred = sum(len(s) for s in pred_sets) / len(pred_sets)
    f1 = micro_f1(pred_sets, true_sets)
    rep = mse_report(np.concatenate(pred_raw), np.concatenate(true_raw))

    return {"f1": f1["f1"], "p": f1["p"], "r": f1["r"],
            "avg_pred": avg_pred, "max_prob": max_prob,
            "w_mae_g": w_err_o / max(w_n_o, 1),          # 估重能力（干净口径）
            "w_mae_g_hit": w_err_h / max(w_n_h, 1),      # 最终 JSON 的权重误差
            **rep}

# 可视化
def plot_history(history, out="checkpoint/train_curve.png"):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].plot(ep, [h["loss"] for h in history], label="total")
    ax[0].plot(ep, [h["cls"] for h in history], label="cls")
    ax[0].plot(ep, [h["w"] for h in history], label="weight")
    ax[0].plot(ep, [h["t"] for h in history], label="totals")
    ax[0].set_title("训练损失")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    for k, lab in [("val_f1", "val F1"), ("val_p", "val P"), ("val_r", "val R")]:
        ax[1].plot(ep, [h[k] for h in history], marker="o", ms=3, label=lab)
    ax[1].set_title("验证集 P / R / F1")
    ax[1].set_xlabel("epoch")
    ax[1].legend(); ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

def save_ckpt(payload, path):
    """写临时文件再原子替换。

    Windows 上偶发 RuntimeError 1224（ERROR_USER_MAPPED_FILE）：杀软/索引器
    正在读刚写完的大文件，此时覆盖同名文件会被系统拒绝。重试几次即可。
    """
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    for i in range(6):
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
            return
        except (RuntimeError, OSError) as e:
            if i == 5:
                raise
            print(f"        save 失败({type(e).__name__})，{0.3 * 2 ** i:.1f}s 后重试 {i + 1}/5")
            time.sleep(0.3 * 2 ** i)


def main():
    # ap相当于是一个参数表模板，记录了四个参数
    # a 是个Namespace，属性值就是各个参数。
    ap = argparse.ArgumentParser()                       # 造一个解析器
    ap.add_argument("--unfreeze", default="none",
                    choices=["none", "l4", "l34", "all"])  # 只能取这四个值
    ap.add_argument("--pw-clamp", type=float, default=20.0,
                    dest="pw_clamp")                       # 参数名带横线 → 变量名用下划线
    ap.add_argument("--epochs", type=int, default=EPOCHS)  # 覆盖模块级常量
    ap.add_argument("--tag", default="")                   # 实验名，空则自动生成
    ap.add_argument("--weight-mode", choices=["direct", "prior"], default="direct")
    ap.add_argument("--detach-weight", action="store_true")
    a = ap.parse_args()                                    # 解析 sys.argv

    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 构建新的消融实验文件夹
    tag = a.tag or f"{a.unfreeze}_pw{a.pw_clamp:g}_{datetime.datetime.now():%m%d_%H%M}"
    run_dir = Path("runs") / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "no-git"

    config = {"tag": tag, "unfreeze": a.unfreeze, "pw_clamp": a.pw_clamp,
              "epochs": a.epochs, "batch": BATCH, "lr_head": LR,
              "seed": 0, "commit": commit,
              "thr": THR, "lr_bb": 3e-5, "patience": PATIENCE,
              "weight_mode": a.weight_mode, "detach_weight": a.detach_weight}
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("run dir:", run_dir)

    ckpt_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"

    # dataloader导入
    torch.manual_seed(0)
    train_loader, val_loader, test_loader, vocab, stats = get_loaders(run_dir, num_workers=0)
    recs = load_records("train")
    pos = torch.zeros(vocab["num_classes"])
    for r in recs:
        for it in r["target"]["items"]:
            pos[vocab["name_to_id"][norm(it["name"])]] += 1
    pw = ((len(recs) - pos) / pos.clamp(min=1)).clamp(1, a.pw_clamp)

    # 模型初始化
    prior = compute_weight_prior(vocab) if a.weight_mode == "prior" else None
    model = NutritionNet(vocab["num_classes"], pos_weight=pw,
                         unfreeze=a.unfreeze, weight_mode=a.weight_mode,
                         detach_weight=a.detach_weight, w_prior=prior).to(device)
    print("backbone.training =", model.backbone.training)

    # 对resnet和fc使用不同的学习率
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    hd = list(model.head_cls.parameters()) + list(model.head_w.parameters()) \
       + list(model.head_t.parameters())
    groups = [{"params": hd, "lr": LR}]
    if bb:
        groups.insert(0, {"params": bb, "lr": 3e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=WD)

    best_f1, history = -1.0, []
    bad_count = 0
    for epoch in range(1, a.epochs+1):
        tr = train_one_epoch(model, train_loader, optimizer, device)
        va = evaluate(model, val_loader, vocab, stats, device)
        history.append({"epoch": epoch, **tr, **{f"val_{k}": v for k, v in va.items()}})
        print(f"[{epoch:2d}/{a.epochs}] loss {tr['loss']:.3f} "
            f"(cls {tr['cls']:.2f} w {tr['w']:.2f} t {tr['t']:.2f}) | "
            f"val F1 {va['f1']:.3f} P {va['p']:.3f} R {va['r']:.3f} | "
            f"wMAE {va['w_mae_g']:.1f}g | "
            f"MSE w {va['per_field']['total_weight_g']:.0f} "
            f"kcal {va['per_field']['total_calories_kcal']:.0f}")

        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            bad_count = 0
            save_ckpt({"state_dict": model.state_dict(),
                       "num_classes": vocab["num_classes"],
                       "stats": stats,
                       "epoch": epoch,
                       "val": va,
                       "weight_mode": model.weight_mode,
                       "w_prior": model.w_prior.cpu()}, ckpt_path)
        else:
            bad_count += 1
            print(f"        连续 {bad_count}/{PATIENCE} 轮无提升")
            if bad_count >= PATIENCE:
                print(f"早停于第 {epoch} 轮，最优 {best_f1:.4f}")
                break

    # 持久化 + 评估
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    te = evaluate(model, test_loader, vocab, stats, device)
    print("TEST:", te)

    # 消融结果落盘（附加可视化）
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_history(history, out=str(run_dir / "train_curve.png"))

    row = {"tag": tag, "commit": commit, "unfreeze": a.unfreeze,
           "pw_clamp": a.pw_clamp, "epochs": len(history),
           **{k: te[k] for k in ("f1", "p", "r", "mse", "mae", "w_mae_g")}}
    csv_path = Path("runs.csv")
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            w.writeheader()
        w.writerow(row)

if __name__ == "__main__":
    main()