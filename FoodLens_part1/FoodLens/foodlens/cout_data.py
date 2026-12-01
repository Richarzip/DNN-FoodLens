import json, io, pyarrow as pa
from pathlib import Path
from PIL import Image

SRC = Path(r"D:\FoodLens\FoodLens_part1\advancedcv___food500_cap\default\0.0.0\1b2e0cb098ef3d58584f80bde015207c5a3d00c7")
OUT = Path(r"D:\FoodLens\food500cap")

def rows_of(split):
    for sh in sorted(SRC.glob(f"food500_cap-{split}-*.arrow")):
        with pa.memory_map(str(sh), "r") as s:
            try:
                t = pa.ipc.open_stream(s).read_all()
            except Exception:
                s.seek(0); t = pa.ipc.open_file(s).read_all()
        cat  = t.column("cat").to_pylist()
        imgs = t.column("image").to_pylist()
        caps = t.column("caption").to_pylist()
        for c, im, cap in zip(cat, imgs, caps):
            yield f"{c}/{im['path']}", im["bytes"], cap

def export(split):
    out_rows = []
    for rel, b, cap in rows_of(split):
        dst = OUT / split / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(b)          # 原样写字节：不重编码、无损失、最快
        out_rows.append({"image": rel, "captions": [cap]})
    (OUT / f"{split}.json").write_text(
        json.dumps(out_rows, ensure_ascii=False), encoding="utf-8")
    print(split, len(out_rows))

export("test")