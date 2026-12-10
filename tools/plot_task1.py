"""任务一：训练曲线 + test 对比图 + 汇总 CSV。

用法：
    python tools/plot_task1.py

新增一次训练时，只需在 RUNS 里加一行（history 与 metrics 两个路径）。
缺文件的条目会被跳过，并在终端提示，不会中断其它图。
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(r"D:\FoodLens")
VIZ = ROOT / "viz"
VIZ.mkdir(parents=True, exist_ok=True)

# ---- 在这里登记模型 ---------------------------------------------------------
RUNS = [
    dict(name="ResNet18+GRU", protocol="frozen",
         history=ROOT / "src/task1/weights/frozen_resnet18_gru.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_frozen_gru.json.metrics.json"),
    dict(name="ResNet18+Transformer", protocol="frozen",
         history=ROOT / "src/task1/weights/frozen_resnet18_transformer.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_frozen_transformer.json.metrics.json"),
    dict(name="ViT-B/16+Transformer", protocol="frozen",
         history=ROOT / "src/task1/weights/vit_transformer.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_frozen_vit.json.metrics.json"),
    dict(name="ResNet18+GRU (unf1)", protocol="unf1",
         history=ROOT / "src/task1/weights/unf1_resnet18_gru.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_unf1_gru.json.metrics.json"),
    dict(name="ResNet18+Transformer (unf1)", protocol="unf1",
         history=ROOT / "src/task1/weights/unf1_resnet18_transformer.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_unf1_transformer.json.metrics.json"),
    dict(name="ViT-B/16+Transformer (unf1)", protocol="unf1",
         history=ROOT / "src/task1/weights/unf1_vit_transformer.pt.history.json",
         metrics=ROOT / "data/food500cap/preds_unf1_vit.json.metrics.json"),
]

METRICS = [("BLEU-1", "BLEU-1"), ("BLEU-4", "BLEU-4"), ("METEOR", "METEOR"),
           ("ROUGE-L", "ROUGE-L"), ("CIDEr-D", "CIDEr-D")]
COLORS = ["#2f6fb0", "#c0532c", "#3f8f5c", "#8a5aa8", "#b08a2c", "#5a5a5a"]


def pick_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
        if cand in names:
            return cand
    return "DejaVu Sans"


def load(run):
    hist, metr = run["history"], run["metrics"]
    if not hist.exists() or not metr.exists():
        missing = [str(p) for p in (hist, metr) if not p.exists()]
        print(f"[skip] {run['name']}: 缺 {', '.join(missing)}")
        return None
    h = json.loads(hist.read_text(encoding="utf-8"))
    m = json.loads(metr.read_text(encoding="utf-8"))
    best = max(h, key=lambda r: r.get("val_bleu4", -1))
    return dict(run=run, hist=h, metrics=m, best=best)


def plot_val_bleu(runs, font):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, r in enumerate(runs):
        ep = [x["epoch"] for x in r["hist"]]
        vb = [x.get("val_bleu4", float("nan")) for x in r["hist"]]
        c = COLORS[i % len(COLORS)]
        ax.plot(ep, vb, marker="o", ms=3.5, lw=1.7, color=c, label=r["run"]["name"])
        b = r["best"]
        ax.scatter([b["epoch"]], [b["val_bleu4"]], s=70, facecolors="none",
                   edgecolors=c, lw=1.6, zorder=5)
        ax.annotate(f"{b['val_bleu4']:.4f}", (b["epoch"], b["val_bleu4"]),
                    textcoords="offset points", xytext=(4, 7), fontsize=8, color=c)
    ax.set_xlabel("epoch"); ax.set_ylabel("val BLEU-4")
    ax.set_title("验证集 BLEU-4 随训练轮次的变化（圈=各自最优轮）")
    ax.grid(alpha=.3); ax.legend(fontsize=8.5); ax.set_xticks(range(0, 16, 2))
    fig.tight_layout(); fig.savefig(VIZ / "fig_task1_val_bleu.png", dpi=200); plt.close(fig)


def plot_loss(runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, ax, title in ((("train_loss"), axes[0], "训练损失"),
                           (("val_loss"), axes[1], "验证损失")):
        for i, r in enumerate(runs):
            ep = [x["epoch"] for x in r["hist"]]
            ys = [x.get(key, float("nan")) for x in r["hist"]]
            ax.plot(ep, ys, marker="o", ms=3, lw=1.6, color=COLORS[i % len(COLORS)],
                    label=r["run"]["name"])
        ax.set_xlabel("epoch"); ax.set_ylabel("cross entropy"); ax.set_title(title)
        ax.grid(alpha=.3); ax.set_xticks(range(0, 16, 2))
    axes[0].legend(fontsize=8.5)
    fig.suptitle("训练/验证损失（teacher forcing 下，含 label smoothing 0.1）", fontsize=10)
    fig.tight_layout(); fig.savefig(VIZ / "fig_task1_loss.png", dpi=200); plt.close(fig)


def plot_test(runs):
    import numpy as np
    labels = [k for k, _ in METRICS]
    n = len(runs)
    x = np.arange(len(labels)); w = 0.8 / n
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, r in enumerate(runs):
        vals = [r["metrics"].get(k, 0.0) for k, _ in METRICS]
        pos = x - 0.4 + w * (i + 0.5)
        bars = ax.bar(pos, vals, width=w, color=COLORS[i % len(COLORS)],
                      label=r["run"]["name"])
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.004, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("test 分数"); ax.set_ylim(0, max(0.36, max(
        r["metrics"].get(k, 0) for r in runs for k, _ in METRICS) * 1.18))
    ax.set_title("测试集指标对比（4,938 张，贪心解码）", pad=10)
    ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              frameon=False)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.30)
    fig.savefig(VIZ / "fig_task1_test.png", dpi=200); plt.close(fig)


def write_csv(runs):
    out = ROOT / "experiments_task1.csv"
    cols = ["name", "protocol", "epochs", "best_epoch", "best_val_bleu4",
            "BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D", "count"]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in runs:
            m, b = r["metrics"], r["best"]
            w.writerow([r["run"]["name"], r["run"]["protocol"], len(r["hist"]),
                        b["epoch"], round(b["val_bleu4"], 5)] +
                       [round(m.get(k, 0.0), 5) for k, _ in METRICS] +
                       [m.get("count", "")])
    print(f"CSV -> {out}")


def print_table(runs):
    print(f"{'model':26s}{'epochs':>7s}{'best_ep':>8s}{'val_bleu4':>10s}"
          f"{'BLEU-1':>9s}{'BLEU-4':>9s}{'METEOR':>9s}{'ROUGE-L':>9s}{'CIDEr-D':>9s}")
    for r in runs:
        m, b = r["metrics"], r["best"]
        print(f"{r['run']['name']:26s}{len(r['hist']):7d}{b['epoch']:8d}"
              f"{b['val_bleu4']:10.4f}" +
              "".join(f"{m.get(k, 0):9.4f}" for k, _ in METRICS))


def main():
    font = pick_font()
    plt.rcParams["font.sans-serif"] = [font]
    plt.rcParams["axes.unicode_minus"] = False
    runs = [x for x in (load(r) for r in RUNS) if x]
    if not runs:
        raise SystemExit("没有可用数据")
    print(f"字体: {font}")
    plot_val_bleu(runs, font)
    plot_loss(runs)
    plot_test(runs)
    write_csv(runs)
    print_table(runs)
    print("图片 ->", VIZ / "fig_task1_val_bleu.png", "/", VIZ / "fig_task1_loss.png",
          "/", VIZ / "fig_task1_test.png")


if __name__ == "__main__":
    main()
