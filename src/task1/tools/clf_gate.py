"""在已缓存特征上：训分类头 -> 按置信度决定"是否拼类名" -> val 选阈值、test 报数。

不重提视觉特征；val 描述缓存一次（beam=3），之后重复跑只需几秒。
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

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from clf_probe import train_head, topk                      # noqa: E402
from foodlens.core import TRANSFORM, detok, load_captioner         # noqa: E402
from foodlens.metrics import evaluate                       # noqa: E402

DATA = Path(r"D:\FoodLens\data\food500cap")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(tag):
    obj = torch.load(DATA / f"clf_feats_{tag}.pt", map_location="cpu", weights_only=False)
    return obj["feat"], obj["labels"]


def rows_of(split):
    return json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))


def val_captions(rows):
    cache = DATA / "preds_val_beam3.json"
    if cache.exists():
        return {r["image"]: r["caption"] for r in json.loads(cache.read_text(encoding="utf-8"))}
    from PIL import Image

    ck = torch.load(ROOT / "weights" / "unf1_vit_transformer.pt", map_location="cpu", weights_only=False)
    model, vocab = load_captioner(ck, device=DEV)
    i2n = {v: k for k, v in vocab.items() if isinstance(v, int)}
    out = {}
    for i, r in enumerate(rows):
        img = TRANSFORM(Image.open(DATA / "train" / r["image"]).convert("RGB")).unsqueeze(0).to(DEV)
        with torch.no_grad():
            ids = model.generate(img, beam_size=3, length_penalty=1.0)[0].tolist()
        if 1 in ids:
            ids = ids[ids.index(1) + 1:]
        if 2 in ids:
            ids = ids[:ids.index(2)]
        out[r["image"]] = detok([i2n[j] for j in ids if j > 3])
        if i % 200 == 0:
            print(f"  val 生成 {i}/{len(rows)}", flush=True)
    cache.write_text(json.dumps([{"image": k, "caption": v} for k, v in out.items()],
                                ensure_ascii=False), encoding="utf-8")
    print("val 描述缓存 ->", cache.name)
    return out


def main():
    f_tr, l_tr = load("train")
    f_va, l_va = load("val")
    f_te, l_te = load("test")
    classes = sorted(set(l_tr) | set(l_va) | set(l_te))
    c2i = {c: i for i, c in enumerate(classes)}
    y = lambda ls: torch.tensor([c2i[c] for c in ls])  # noqa: E731

    head = train_head(f_tr, y(l_tr), len(classes), DEV, epochs=100)
    d_va, log_va = topk(head, f_va.to(DEV), y(l_va).to(DEV))
    d_te, log_te = topk(head, f_te.to(DEV), y(l_te).to(DEV))
    print(f"val top-1 {d_va[1]*100:.2f}%   test top-1 {d_te[1]*100:.2f}%")

    conf_va, idx_va = torch.softmax(log_va, 1).max(1)
    conf_te, idx_te = torch.softmax(log_te, 1).max(1)

    va_rows, te_rows = rows_of("val_clean"), rows_of("test")
    vcaps = val_captions(va_rows)
    tpreds = {r["image"]: r for r in json.loads((DATA / "preds_unf1_vit_beam3.json").read_text(encoding="utf-8"))}

    def build(rows, idx, conf, thr, is_val):
        out = []
        for r, i, c in zip(rows, idx.tolist(), conf.tolist()):
            if is_val:
                cap, refs = vcaps[r["image"]], r["captions"]
            else:
                b = tpreds[r["image"]]
                cap, refs = b["caption"], b["references"]
            if c >= thr:
                cap = f"{classes[i]}, {cap}"
            out.append({"caption": cap, "references": refs})
        return out

    print("\n阈值扫描（val，1,977 张）")
    best = (1.1, 0.0)
    for thr in (1.1, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.0):
        m = evaluate(build(va_rows, idx_va, conf_va, thr, True))
        flag = ""
        if m["CIDEr-D"] > best[1]:
            best = (thr, m["CIDEr-D"])
            flag = "  <- best"
        print(f"  thr {thr:.1f}  CIDEr-D {m['CIDEr-D']:.4f}  BLEU-4 {m['BLEU-4']:.4f}{flag}")

    thr = best[0]
    print(f"\n采用 val 最优阈值 {thr:.1f}，test 复测（不调参）")
    for tag, t in (("不拼", 1.1), (f"门控 thr={thr:.1f}", thr), ("全拼", 0.0)):
        m = evaluate(build(te_rows, idx_te, conf_te, t, False))
        print(f"  {tag:14s} BLEU-4 {m['BLEU-4']:.4f}  METEOR {m['METEOR']:.4f}  "
              f"ROUGE-L {m['ROUGE-L']:.4f}  CIDEr-D {m['CIDEr-D']:.4f}")


if __name__ == "__main__":
    main()
