"""把 HF arrow 缓存里的 Food-500 Cap 全量导出成 data/food500cap/{train,test}。

- 图片按原始相对路径落盘（<cat>/<file>.jpg），字节原样写，不重编码
- 同时生成 <split>.json：[{"image": "cat/file.jpg", "captions": ["..."]}]
- 已存在的文件跳过，可重复运行
"""
import json
import time
from collections import Counter
from pathlib import Path

import pyarrow.ipc as ipc

ARROW_DIR = Path(r"D:\FoodLens\legacy\FoodLens_part1\advancedcv___food500_cap"
                 r"\default\0.0.0\1b2e0cb098ef3d58584f80bde015207c5a3d00c7")
OUT = Path(r"D:\FoodLens\data\food500cap")


def main():
    shards = sorted(ARROW_DIR.glob("*.arrow"))
    print(f"{len(shards)} shards")

    for split in ("train", "test"):
        rows, skipped, t0 = [], 0, time.time()
        for shard in shards:
            # 分片名里带 split：train-0000x-of-0000y.arrow
            if f"-{split}-" not in shard.name:
                continue
            with ipc.open_stream(shard) as reader:
                for batch in reader:
                    d = batch.to_pydict()
                    for img, cat, cap in zip(d["image"], d["cat"], d["caption"]):
                        rel = Path(cat) / Path(img["path"].replace("\\", "/")).name
                        dst = OUT / split / rel
                        rows.append({"image": rel.as_posix(), "captions": [cap]})
                        if dst.exists():
                            skipped += 1
                            continue
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(img["bytes"])

        (OUT / f"{split}.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        cats = Counter(r["image"].split("/")[0] for r in rows)
        dups = len(rows) - len({r["image"] for r in rows})
        print(f"{split}: {len(rows)} 条 / {len(cats)} 类 / 重复路径 {dups} / "
              f"已存在跳过 {skipped} / {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()


