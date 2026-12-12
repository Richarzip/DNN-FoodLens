"""按"参考里是否含类名"分组，看拼接类名分别在两组上的收益/损失。"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from pathlib import Path as P  # noqa: F401

from foodlens.metrics import cider_d, metric_tokens
from clf_probe import class_of

DATA = Path(r"D:\FoodLens\data\food500cap")


def main():
    preds = json.loads((DATA / "preds_unf1_vit_beam3.json").read_text(encoding="utf-8"))
    cache = DATA / "clf_last_test_names.json"
    names = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

    # 没有缓存预测名就现训一次头（特征已缓存，约 1 分钟）
    if not names:
        f_tr, l_tr = torch.load(DATA / "clf_feats_train.pt", map_location="cpu", weights_only=False).values()
        f_te, l_te = torch.load(DATA / "clf_feats_test.pt", map_location="cpu", weights_only=False).values()
        sys.path.insert(0, str(ROOT / "tools"))
        from clf_probe import train_head, topk
        classes = sorted(set(l_tr) | set(l_te))
        c2i = {c: i for i, c in enumerate(classes)}
        head = train_head(f_tr, torch.tensor([c2i[c] for c in l_tr]), len(classes), "cuda", epochs=100)
        _, logits = topk(head, f_te.to("cuda"), torch.tensor([c2i[c] for c in l_te]).to("cuda"))
        idx = logits.argmax(1).cpu().tolist()
        names = {p["image"]: classes[i] for p, i in zip(preds, idx)}
        cache.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")

    rows = []
    for p in preds:
        true = class_of(p["image"])
        ref = " ".join(p["references"]).lower().replace("_", " ")
        rows.append((p, true, names[p["image"]], true in ref))

    for label, flag in (("参考含类名", True), ("参考不含类名", False)):
        sub = [r for r in rows if r[3] is flag]
        refs = [[metric_tokens(s) for s in r[0]["references"]] for r in sub]
        base = cider_d(refs, [metric_tokens(r[0]["caption"]) for r in sub])[0]
        pred = cider_d(refs, [metric_tokens(f"{r[2]}, {r[0]['caption']}") for r in sub])[0]
        true_ = cider_d(refs, [metric_tokens(f"{r[1]}, {r[0]['caption']}") for r in sub])[0]
        print(f"{label}  n={len(sub):5d}  不拼 {base:.4f}  预测名 {pred:.4f}  真名 {true_:.4f}")


if __name__ == "__main__":
    main()
