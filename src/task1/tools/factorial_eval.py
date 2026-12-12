"""2x2 分解：有/无「真类名」 x 模板/模型 两种文本，看 CIDEr。"""
import json
import sys
from pathlib import Path

TASK1 = Path(r"D:\FoodLens\src\task1")
sys.path.insert(0, str(TASK1))
sys.path.insert(0, str(TASK1 / "tools"))

from foodlens.metrics import cider_d, metric_tokens
from clf_probe import class_of

DATA = Path(r"D:\FoodLens\data\food500cap")


def main():
    preds = json.loads((DATA / "preds_unf1_vit_beam3.json").read_text(encoding="utf-8"))
    refs = [[metric_tokens(s) for s in p["references"]] for p in preds]
    cls = [class_of(p["image"]) for p in preds]

    def ev(caps):
        return cider_d(refs, [metric_tokens(c) for c in caps])[0]

    rows = [
        ("无名字 x 固定句", ["a plate of food"] * len(preds)),
        ("有名字 x 固定句", [f"a plate of {c}" for c in cls]),
        ("无名字 x 模型句", [p["caption"] for p in preds]),
        ("有名字 x 模型句", [f"{c}, {p['caption']}" for c, p in zip(cls, preds)]),
    ]
    for name, caps in rows:
        print(f"{name:18s} CIDEr {ev(caps):.4f}")
    # 平均句长，确认模板/模型都合法
    print("mean tokens:", {n: round(sum(len(metric_tokens(c)) for c in caps) / len(caps), 1) for n, caps in rows})


if __name__ == "__main__":
    main()
