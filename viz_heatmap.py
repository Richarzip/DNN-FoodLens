"""可视化 CascadeNet 的每类热图（CAM），用来直观判断「面积」到底有没有抓对位置。

每个样本输出两张图到 viz/：
    detail_<dish>.png   原图 + 每个原料一张叠加热图（标题带 概率 / 面积 / 预测克数）
    overview.png        所有样本的原图与 top-1 类热图拼成一张，快速扫一眼

用法：
    python viz_heatmap.py --n 4                        # 默认 test、runs_cascade/area_l4
    python viz_heatmap.py --n 6 --k 3 --split val
    python viz_heatmap.py --all-classes --n 1           # 1 张图的 156 类热图总览
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from prepare import DATA_ROOT, eval_transform, load_records
from train_cascade import CascadeNet

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def forward_maps(model, pixel, device):
    """返回 logits[B,C,7,7]、peak[B,C]、area[B,C]、w[B,C]。"""
    x = pixel.to(device)
    f = model.backbone(x)
    logits = model.cam(f)
    peak = logits.flatten(2).amax(dim=-1)
    area = torch.sigmoid(logits).sum(dim=(2, 3))
    w = model.head_w(model.pool(f).flatten(1)) + model.wa * torch.log1p(area) + model.wb * peak
    return logits.cpu(), peak.cpu(), area.cpu(), w.cpu()


def overlay(ax, img, heat):
    """img: [3,224,224] 张量；heat: [7,7] -> 上采样后叠加。"""
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
    h = heat[None, None]
    h = F.interpolate(h, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    h = (h - h.min()) / (h.max() - h.min() + 1e-6)
    ax.imshow(h.numpy(), cmap="jet", alpha=0.45)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs_cascade/area_l4/best.pt")
    ap.add_argument("--vocab", default="runs/F1_e40/vocab.json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=4, help="看几张图")
    ap.add_argument("--k", type=int, default=3, help="每张图额外展示前 k 个预测类")
    ap.add_argument("--out", default="viz")
    ap.add_argument("--all-classes", action="store_true", help="只画 1 张图的全部 156 类")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    id2name = {int(k): v for k, v in vocab["id_to_name"].items()}
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = CascadeNet(vocab["num_classes"], cascade=True)
    model.load_state_dict(ck["state"])
    model.to(a.device).eval()

    recs = [r for r in load_records(a.split) if (DATA_ROOT / r["image"]).exists()][:a.n]
    tf = eval_transform()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {a.device} | {len(recs)} 张 | 输出到 {out_dir}")

    overview = []

    for rec in recs:
        img = tf(Image.open(DATA_ROOT / rec["image"]).convert("RGB"))
        logits, peak, area, w = forward_maps(model, img[None], a.device)
        prob = torch.sigmoid(peak[0]).numpy()
        area0, w0 = area[0].numpy(), torch.expm1(w[0]).clamp(min=0).numpy()

        gt = [it["name"] for it in rec["target"]["items"]]
        gt_ids = [vocab["name_to_id"][g] for g in gt if g in vocab["name_to_id"]]
        topk = prob.argsort()[::-1][:a.k]
        show = list(dict.fromkeys(gt_ids + topk.tolist()))[:max(6, a.k + len(gt_ids))]
        show = show[:6]

        if a.all_classes:
            fig, axes = plt.subplots(12, 13, figsize=(26, 24))
            for c, ax in enumerate(axes.flat):
                if c >= vocab["num_classes"]:
                    ax.axis("off"); continue
                overlay(ax, img, logits[0, c])
                ax.set_title(f"{id2name[c]}\n{prob[c]:.2f}", fontsize=5)
            fig.suptitle(f"{rec['dish_id']} 全部 {vocab['num_classes']} 类热图", fontsize=14)
            fig.tight_layout()
            fig.savefig(out_dir / f"all_{rec['dish_id']}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            continue

        fig, axes = plt.subplots(1, len(show) + 1, figsize=(3.2 * (len(show) + 1), 3.6))
        axes[0].imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        axes[0].axis("off")
        axes[0].set_title("原图\n" + ", ".join(gt[:4]), fontsize=8)
        for ax, c in zip(axes[1:], show):
            overlay(ax, img, logits[0, c])
            tag = "GT" if c in gt_ids else ""
            ax.set_title(f"{id2name[c]} {tag}\np={prob[c]:.2f} area={area0[c]:.1f}\nŵ={w0[c]:.0f}g",
                         fontsize=8)
        fig.suptitle(f"{rec['dish_id']} | GT: {', '.join(gt)}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"detail_{rec['dish_id']}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        # overview 用「概率最高的那一类」与原图并排
        c1 = int(topk[0])
        overview.append((img, logits[0, c1], rec["dish_id"], id2name[c1], prob[c1]))

    if overview and not a.all_classes:
        fig, axes = plt.subplots(2, len(overview), figsize=(3.6 * len(overview), 7.2))
        if len(overview) == 1:
            axes = axes.reshape(2, 1)
        for i, (img, heat, dish, name, p) in enumerate(overview):
            axes[0, i].imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[0, i].axis("off")
            axes[0, i].set_title(dish, fontsize=8)
            overlay(axes[1, i], img, heat)
            axes[1, i].set_title(f"top1: {name} p={p:.2f}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "overview.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("wrote", out_dir / "overview.png")

    for p in sorted(out_dir.glob("*.png")):
        print(" -", p)


if __name__ == "__main__":
    main()
