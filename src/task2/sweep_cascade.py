"""在 val 上扫阈值（CascadeNet 版，不重训）。

    python sweep_cascade.py area_l4

读 runs_cascade/<tag>/{best.pt, vocab.json, stats.json}，
一次性收集 val 的概率矩阵 P[414,156]，然后对每个阈值重算 tp/fp/fn，
输出 runs_cascade/<tag>/threshold.json 并打印 P/R/F1 曲线表。

之所以要独立一个脚本：老的 sweep.py 只认 runs/<tag>/best.pt + train.NutritionNet，
而最终模型在 runs_cascade/ 且是 CascadeNet。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare import build_vocab, compute_stats
from train_cascade import CascadeNet, build_loaders


def collect_probs(model, loader, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["pixel"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(x)
            P.append(torch.sigmoid(out["logits"].float()).cpu().numpy())
            Y.append(batch["labels"].numpy())
    return np.concatenate(P).astype(np.float32), np.concatenate(Y).astype(np.float32)


def sweep(P, Y, lo=0.30, hi=0.90, step=0.02):
    rows = []
    for t in np.arange(lo, hi + 1e-9, step):
        pred = P > t
        tp = int(np.logical_and(pred, Y > 0.5).sum())
        fp = int(np.logical_and(pred, Y <= 0.5).sum())
        fn = int(np.logical_and(~pred, Y > 0.5).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"thr": round(float(t), 3), "f1": round(f, 4),
                     "p": round(p, 4), "r": round(r, 4),
                     "tp": tp, "fp": fp, "fn": fn})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="runs_cascade/<tag>")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    run_dir = Path("runs_cascade") / a.tag
    if not (run_dir / "best.pt").exists():
        raise SystemExit(f"找不到 {run_dir / 'best.pt'}，已有 tag: "
                         + ", ".join(p.name for p in Path("runs_cascade").iterdir() if p.is_dir()))

    device = torch.device(a.device)
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))

    model = CascadeNet(ck["num_classes"], pretrained=False,
                       cascade=ck.get("cascade", True)).to(device)
    model.load_state_dict(ck["state"])

    loaders = build_loaders(vocab, stats, num_workers=a.workers)
    P, Y = collect_probs(model, loaders[a.split], device)
    print(f"{a.tag} / {a.split}: {P.shape[0]} 张, 正样本 {int(Y.sum())}")

    rows = sweep(P, Y)
    best = max(rows, key=lambda r: r["f1"])
    print(f"{'thr':>5} {'F1':>7} {'P':>7} {'R':>7}")
    for r in rows:
        mark = "  <- best" if r is best else ""
        print(f"{r['thr']:5.2f} {r['f1']:7.4f} {r['p']:7.4f} {r['r']:7.4f}{mark}")
    print(f"\nbest thr={best['thr']}  F1={best['f1']}  P={best['p']}  R={best['r']}")

    out = run_dir / "threshold.json"
    out.write_text(json.dumps({"tag": a.tag, "split": a.split, "best": best,
                               "curve": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
