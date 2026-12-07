# data/ 目录说明

数据不入库（`.gitignore` 里 `data/*`，只放行本文件）。两份数据集分属两个任务，互不混用。

```
data/
├── n5k/                              # 任务二：nutrition5k-student-v1
│   ├── annotations/
│   │   ├── train.jsonl               2,338 行
│   │   ├── val.jsonl                   414 行
│   │   └── test.jsonl                  506 行
│   └── images/
│       ├── train/                    dish_*.png
│       ├── val/
│       └── test/                     共 3,258 张 PNG，1.22 GB
└── food500cap/                       # 任务一：Food-500 Cap（老师指定）
    ├── train/                        494 个类别子目录，19,877 张 JPEG，2.4 GB
    ├── train.json                    [{"image": "类/文件名.jpg", "captions": ["..."]}]
    ├── test/                         494 个类别子目录，4,938 张 JPEG，0.6 GB
    └── test.json                     同上格式，4,938 条
```

## 两个数据集的用途

| | `n5k/` | `food500cap/` |
|---|---|---|
| 任务 | 任务二（图像 → 结构化 JSON） | 任务一（图像 → 自然语言描述） |
| 训练用 | train.jsonl + images/train（2,338） | train.json + train/（19,877 张，每类 39–50） |
| 评测用 | test.jsonl + images/test（506 张） | test.json + test/（每类 8–10 张） |
| 标注形态 | 原料名 + 克数 + 5 个总量字段 | 每图 1 条英文描述（单参考） |
| 图像域 | 托盘俯拍 | 菜品特写 |
| 类别数 | 原料 158 种（train∪val 156） | 类名 514 个字符串，落到 494 个目录 |

## 获取方式

- **n5k**：课程"教学云平台"提供，原始包为 `annotations.zip` + `images/`，解压后按上面的结构放。
- **food500cap**：原始数据是 HF `advancedcv/Food500Cap`（3.0 GB，9 个 parquet）。本机已有一份
  `datasets` 的 arrow 缓存（7 个分片，2.9 GB，含原始 JPEG 字节），用
  `pyarrow.ipc.open_stream` 逐分片读、按 `cat/<filename>` 原样写出的脚本是 `temp/export_food500cap.py`。
  注意 `datasets.load_from_disk` 对那份缓存会报 `neither a Dataset directory nor a DatasetDict`（缺 `state.json`）。

## 注意

- `n5k` 的 `target_text` 与 `json.dumps(target, ensure_ascii=False, separators=(",", ":"))` 逐字节一致，
  因此文本指标必须以同一紧凑序列化为参考（默认 `json.dumps` 带空格会导致 0 匹配）。
- `total_weight_g` 不等于 `items` 克数之和（中位差 0.9 g，41.9% 样本差 >5 g，最大 685.6 g），
  不要用求和替代总量头。
- `test.jsonl` 只用于最终评测，调阈值、选模型一律用 `val`。
