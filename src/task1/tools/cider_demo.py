"""用一条真实样本演示 CIDEr-D 的打分（IDF 语料 = 全部 4,938 张参考）。"""
import json
import sys
from pathlib import Path

TASK1 = Path(r"D:\FoodLens\src\task1")
sys.path.insert(0, str(TASK1))

from foodlens.metrics import cider_d, metric_tokens

DATA = Path(r"D:\FoodLens\data\food500cap")


def main():
    preds = json.loads((DATA / "preds_unf1_vit_beam3.json").read_text(encoding="utf-8"))
    idx = next(i for i, p in enumerate(preds) if "brussels" in p["references"][0].lower())
    ref = preds[idx]["references"][0]
    print("参考:", ref, "\n")

    refs = [[metric_tokens(s) for s in p["references"]] for p in preds]
    base = [metric_tokens(p["caption"]) for p in preds]

    def score(cap):
        hyps = list(base)
        hyps[idx] = metric_tokens(cap)
        return cider_d(refs, hyps)[1][idx]

    cands = [
        ("原样复制参考", ref),
        ("只写配料(无菜名)", "olives and celery with some green vegetables"),
        ("正确菜名+简单描述", "brussels sprouts with olives and celery"),
        ("写错菜名", "broccoli with olives and celery"),
        ("通用模板", "a plate of food"),
        ("模板重复三遍", "a plate of food, a plate of food, a plate of food"),
        ("无关句子", "a red car parked on the street"),
        ("模型自己的输出", preds[idx]["caption"]),
    ]
    for name, cap in cands:
        print(f"{name:16s} {score(cap):6.3f}  |  {cap[:72]}")


if __name__ == "__main__":
    main()
