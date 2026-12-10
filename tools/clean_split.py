"""从 train_split / val 中剔除与 test 完全相同的图片（像素级 md5）。

背景：Food-500 Cap 里有 8 组类别名大小写不同的文件夹（如 Bacon_Explosion /
Bacon_explosion），同一张图被同时放进了 train 与 test。实测 train_split 里 106 张、
val 里 20 张与 test 重复，合计 126 张。训练前必须剔除，否则测试集指标被污染。

用法（在 D:\\FoodLens 下）：
    .venv\\Scripts\\python.exe tools\\clean_split.py
输出：
    data\\food500cap\\train_split_clean.json
    data\\food500cap\\val_clean.json
原始 train_split.json / val.json 不动。
"""
import collections
import hashlib
import json
import pathlib

BASE = pathlib.Path(r"data\food500cap")
TRAIN_ROOT = BASE / "train"
TEST_ROOT = BASE / "test"


def md5(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cls_of(row: dict) -> str:
    return row["image"].split("/")[0]


def main() -> None:
    test_rows = json.loads((BASE / "test.json").read_text(encoding="utf-8"))
    test_md5 = {md5(TEST_ROOT / r["image"]) for r in test_rows}
    print(f"test: {len(test_rows)} 张，{len(test_md5)} 个不同哈希")

    for name, out_name in (("train_split.json", "train_split_clean.json"),
                           ("val.json", "val_clean.json")):
        rows = json.loads((BASE / name).read_text(encoding="utf-8"))
        kept = [r for r in rows if md5(TRAIN_ROOT / r["image"]) not in test_md5]
        dropped = len(rows) - len(kept)
        print(f"{name}: {len(rows)} -> {len(kept)}（剔除 {dropped}）")
        (BASE / out_name).write_text(
            json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")

    # 剔除后若有类别在 val 里一张不剩，从 train 里补一张，保证类别覆盖
    train = json.loads((BASE / "train_split_clean.json").read_text(encoding="utf-8"))
    val = json.loads((BASE / "val_clean.json").read_text(encoding="utf-8"))
    val_cls = collections.Counter(cls_of(r) for r in val)
    missing = [c for c in {cls_of(r) for r in train} if val_cls[c] == 0]
    if missing:
        by_cls = collections.defaultdict(list)
        for r in train:
            by_cls[cls_of(r)].append(r)
        moved = []
        for c in missing:
            r = by_cls[c].pop()
            train.remove(r)
            val.append(r)
            moved.append(r["image"])
        print(f"为 {len(missing)} 个缺 val 的类别各补 1 张：{moved[:5]} ...")
        (BASE / "train_split_clean.json").write_text(
            json.dumps(train, ensure_ascii=False, indent=1), encoding="utf-8")
        (BASE / "val_clean.json").write_text(
            json.dumps(val, ensure_ascii=False, indent=1), encoding="utf-8")

    # 终检
    assert not ({md5(TRAIN_ROOT / r["image"]) for r in train} & test_md5)
    assert not ({md5(TRAIN_ROOT / r["image"]) for r in val} & test_md5)
    print(f"最终: train={len(train)} val={len(val)} "
          f"val 类别覆盖={len({cls_of(r) for r in val})}")
    print("OK：train/val 与 test 已无重复图片")


if __name__ == "__main__":
    main()
