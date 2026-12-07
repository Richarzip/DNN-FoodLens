# DNN-FoodLens · 食物图像 → 结构化膳食记录

NNDL 课程设计《图像描述生成》· 任务二：输入一张食物图，输出满足预定义 Schema 的 JSON。

```json
{
  "items": [{"name": "brussels sprouts", "weight_g": 84.1},
            {"name": "olives", "weight_g": 78.2}],
  "total_weight_g": 233.1,
  "total_calories_kcal": 165.9,
  "protein_g": 7.5,
  "fat_g": 6.0,
  "carbohydrate_g": 24.7
}
```

## 结果（test 506 张）

| 指标 | 本模型 | 基线 |
|---|---|---|
| micro-F1 | **0.4299** | 常量最高频 0.049 |
| MSE（5 字段均值） | **3053.6** | 中位数 16504.3 |
| 重量 MAE | 29.5 g（命中口径）/ 33.2 g（系统口径） | 查类中位数 27.85 g |

完整实验记录见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)，逐次运行汇总见 [docs/experiments.csv](docs/experiments.csv)，中期报告见 [docs/中期报告.docx](docs/中期报告.docx)。

## 方法

`resnet18（解冻 layer4）` → `1×1 conv` 得到 156 类热图 → 空间 max（哪类存在）+ 软面积（热区多大）
→ 重量头（`head_w(f) + wa·log1p(area) + wb·peak`）→ 级联总量头（吃 `[特征, 类别概率, 预测重量]`）。

三头分别对应三类监督：多标签 BCE（认菜）、masked SmoothL1（各原料克数，log 空间）、SmoothL1（5 个总量，标准化空间）。

## 目录结构

```
data/                 统一数据根（不入库） 见 data/README.md
  n5k/                任务二：annotations + images
  food500cap/         任务一：test 图 + test.json
src/task1/            任务一（同事实现）：foodlens 包 + weights
src/task2/            任务二（本人）：数据层、模型、推理、评测、LoRA
docs/                 中期报告、实验记录与汇总表
runs*/                实验产物（只提交 json 记录）
legacy/               旧版本代码与一次性脚本（仅本地）
```

## 快速开始

```powershell
# 1. 环境
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. 数据（nutrition5k-student-v1，放在 data\n5k\ 下）
#    期望 data\n5k\annotations\{train,val,test}.jsonl + data\n5k\images\{train,val,test}\*.png

# 3. 单图推理 → Schema JSON
python src\task2\predict.py --images data\n5k\images\test\dish_1556575327.png

# 4. 批量推理 → preds.json（506 张约 21 s）
python src\task2\predict.py --out preds.json

# 5. 评测（复现上面的 F1 / MSE / wMAE）
python src\task2\eval.py --preds preds.json
```

以上命令都在仓库根目录执行：脚本按自身所在目录导入模块，产物仍写到根目录的 `runs*/`。

模型权重：`runs_cascade/area_l4/best.pt`（约 44 MB），词表 `runs/F1_e40/vocab.json`，均为默认参数。

## 与队友系统对接

`diet_provider.py` 实现了 `foodlens.interfaces.DietProvider`，可直接挂到任务一的 `CaptionService` 上：

```python
import sys; sys.path.insert(0, "src/task1")          # 任务一的包
sys.path.insert(0, "src/task2")                      # 任务二的模块
from foodlens.service import CaptionService
from diet_provider import NutritionProvider

service = CaptionService("src/task1/weights/transformer_finetuned.pt")
out = service.run("data/n5k/images/test/dish_1556575327.png",
                  diet=NutritionProvider("runs_cascade/area_l4/best.pt",
                                         "runs/F1_e40/vocab.json"))
# out["caption"] = 任务一生成的文字描述
# out["diet"]    = 上文的 Schema JSON
```

任务二只吃图像；`caption` 参数保留是为了满足接口签名。

## 文件

| 文件 | 作用 |
|---|---|
| `src/task2/prepare.py` | 数据读取、词表、归一化统计、`FoodDataset` |
| `legacy/train_three_head.py` | 三头回归基线（历史版本，已归档） |
| `src/task2/train_cls.py` | 纯分类 + 读出方式对照（heatmap / fc / attn） |
| `src/task2/train_cascade.py` | **主模型**：面积读出 + 级联总量头 |
| `src/task2/baseline_seq2seq.py` | 对比模型 A：任务一 seq2seq 生成 JSON |
| `src/task2/predictors.py` / `predict.py` | 推理适配层与 CLI |
| `src/task2/diet_provider.py` | `DietProvider` 实现（接队友服务） |
| `src/task2/metrics.py` / `eval.py` | 指标定义与离线评测 |
| `src/task2/schema.py` | Schema 组装与校验 |
| `src/task2/lora/` | 对比模型 B：Qwen3-VL-2B 的 LoRA 训练与评测 |
| `src/task1/foodlens/` | 任务一（同事实现）：Captioner + 服务 + 指标 |

## 复现实验

```powershell
python src\task2\train_cascade.py --unfreeze l4 --epochs 15 --tag area_l4     # 主模型
python src\task2\train_cls.py --unfreeze l4 --head heatmap --epochs 15 --tag cls_l4
python src\task2\baseline_seq2seq.py --unfreeze l4 --epochs 30 --tag seq2seq_l4
```

每次运行写入 `runs*/<tag>/`：`config.json`（含 git commit）、`history.json`、`result.json`、`train_curve.png`、`best.pt`。
