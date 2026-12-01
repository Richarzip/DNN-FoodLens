"""批量推理 CLI：任意 provider → Schema JSON。

用法：
  python predict.py --limit 20
  python predict.py --thr 0.6 --out preds.json
"""
import argparse
import json
import time
from pathlib import Path

from predictors import PREDICTORS
from schema import validate_record


def list_images(src):
    p = Path(src)
    if p.is_file():
        return [p]
    return sorted(p.glob("*.png")) + sorted(p.glob("*.jpg"))


def build_predictor(a):
    """按 provider 组装参数。新模型参数不同，就在这里加一个分支。"""
    if a.provider == "multihead":
        return PREDICTORS[a.provider](
            ckpt=a.checkpoint, vocab=a.vocab,
            thr=a.thr, device=a.device, clamp=not a.no_clamp)
    raise ValueError(f"未知 provider: {a.provider}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="multihead", choices=list(PREDICTORS))
    ap.add_argument("--checkpoint", default="runs/F1_e40/best.pt")
    ap.add_argument("--vocab", default="runs/F1_e40/vocab.json")
    ap.add_argument("--images", default="data/images/test", help="图片目录或单张图片")
    ap.add_argument("--out", default="preds.json")
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="0 表示全跑")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-clamp", action="store_true", help="总量不做 0 截断")
    a = ap.parse_args()

    pred = build_predictor(a)
    paths = list_images(a.images)
    if a.limit:
        paths = paths[:a.limit]
    assert paths, f"没找到图片: {a.images}"

    t0 = time.time()
    results = []
    for p in paths:
        rec = pred.predict(str(p))
        validate_record(rec)                      # 坏数据当场炸，别等算指标才发现
        results.append({"image": p.name, "prediction": rec})

    Path(a.out).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    dt = time.time() - t0
    n_items = sum(len(r["prediction"]["items"]) for r in results)
    print(f"{len(results)} 张 → {a.out}  用时 {dt:.1f}s ({dt / len(results) * 1000:.0f} ms/张)")
    print(f"平均原料数: {n_items / len(results):.2f}")


if __name__ == "__main__":
    main()
