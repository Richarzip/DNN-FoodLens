# 任务一实验记录（2026-12-09 起）

任务二见 [`EXPERIMENTS.md`](EXPERIMENTS.md)。本文只记任务一（Food-500 Cap 图像描述），
数字全部来自 `src/task1` 的代码与本地权重，`experiments_task1.csv` 是同一份数据的机器可读版。

## 0. 一句话结论

在**全冻结**协议下，ViT-B/16 的冻结特征明显强于 ResNet18（BLEU-4 +27.5%、CIDEr-D +34.4%，五项指标同向）；
但三条 loss 曲线到 15 轮仍未走平，且 checkpoint 由 500 张验证子集的 BLEU-4 选出，**当前排名只是阶段性结论**。

## 1. 数据

| 项 | 值 |
|---|---|
| 数据集 | `advancedcv/Food500Cap`，导出为 `data/food500cap/{train,test}` |
| test | 4,938 张、494 类、单参考描述、平均 18.6 token |
| train/val | clean 切分后 **17,774 / 1,977**（500 类分层，sha1 抽样） |
| 泄漏处理 | 与 test 字节相同的 126 张已剔除（8 组仅大小写不同的类目录所致） |

## 2. 协议（三个模型完全一致）

- 主干 **全冻结**（`--unfreeze-blocks 0`）；只训 `proj` + 解码器
- 15 epochs、batch 32、AdamW、解码器 lr 1e-4（编码器 lr 不生效）
- label smoothing 0.1（仅训练）、tie weights、梯度裁剪 1.0
- checkpoint 由 **500 张**验证子集的 BLEU-4 选出（`--val-bleu-limit 500`）
- 评测：test 4,938 张、**贪心解码**、NFKC 分词

## 3. 结果（test 4,938 张）

| 模型 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|---|---|---|
| ResNet18 + GRU | 0.2851 | 0.1281 | 0.0623 | 0.0282 | 0.1818 | 0.2380 | 0.1525 |
| ResNet18 + Transformer | 0.2637 | 0.1214 | 0.0589 | 0.0259 | 0.1791 | 0.2352 | 0.1447 |
| **ViT-B/16 + Transformer** | 0.2759 | 0.1321 | 0.0675 | **0.0330** | **0.1884** | **0.2480** | **0.1945** |

参照线（同一 test）：只报最高频词 BLEU-4 ≈ 0.0013；固定一句话 0.0013 / METEOR 0.0610；
随机取他人描述 0.0089 / 0.1271；取同类另一张图的描述 **0.0802**。
即：当前最好模型只有"同类检索"的 41%。

## 4. 结论与解释

1. **特征质量是第一位的**：ViT 对 ResNet+Transformer 的 BLEU-4 提升 27.5%、CIDEr-D 提升 34.4%，
   五项指标方向一致，量级超过选点噪声。
2. **冻结条件下解码器排序反转**：GRU（0.0282）> Transformer（0.0259）；而旧解冻权重上是
   Transformer（0.0445）> GRU（0.0368）。解释：Transformer 解码器的 refiner + 交叉注意力（约 3.4M 参数）
   需要可训练特征才能学到有用对齐，特征冻死时更容易拟合噪声。
3. **冻结的代价大于"换更强特征"**：解冻 1 的 ResNet+Transformer（0.0445，旧划分）仍高于冻结的
   ViT（0.0330）。瓶颈首先是"特征能否适配"，其次才是"特征多强"。
4. **仍需注意**：三个模型 BLEU-1 都在 0.26–0.29，BLEU-4 只有 0.026–0.033，说明"词对得上、句子结构不对"，
   与"30% 输出以 `a plate of` 开头、菜名命中率 5.9%"的诊断一致。

## 5. 已知问题（写报告时必须交代）

- **未收敛**：三条 loss 到第 15 轮仍在下降，无过拟合迹象；15 轮是预算，不是最优。
- **选点噪声大**：500 张子集的 BLEU-4 逐轮波动可达 ±0.005，比模型间差距还大；
  相邻轮次出现 0.0193 → 0.0085 → 0.0242 的跳变。因此"best checkpoint"是噪声高点，test 数字带选择偏差。
- **协议不可混比**：解冻版（旧划分、15 轮、500 val）与冻结版（clean 划分、15 轮、500 val）不是同一实验，
  表内要比只和同组比。

## 6. 进行中 / 下一步

- 解冻版重训：`--unfreeze-blocks 1 --epochs 20 --val-bleu-limit 1977`（全量 val 选点）
  - `unf1_resnet18_transformer`、`unf1_resnet18_gru` 已完成
  - `unf1_vit_transformer` 训练中
- 之后：分析 ViT 的 BLEU-1 与 BLEU-4 落差（词对但结构不变）、模板坍缩是否缓解

## 7. 复现

```powershell
cd D:\FoodLens\src\task1
$env:TORCH_HOME = 'D:\FoodLens\_hf\torch'; $env:NLTK_DATA = 'D:\FoodLens\nltk_data'
$d = 'D:\FoodLens\data\food500cap'

# 训练（以冻结组为例；解冻组把 0 换成 1、15 换成 20、500 换成 1977）
python -u -m foodlens train --model vit_b16 --train $d\train_split_clean.json --val $d\val_clean.json `
  --root $d\train --checkpoint weights\frozen_vit_transformer.pt `
  --epochs 15 --batch-size 32 --unfreeze-blocks 0 --val-bleu-limit 500

# 评测
python -u -m foodlens evaluate --checkpoint weights\frozen_vit_transformer.pt `
  --data $d\test.json --root $d\test --output $d\preds_frozen_vit.json --beam-size 1

# 汇总图与 CSV
python D:\FoodLens\tools\plot_task1.py
```

数据切分脚本：`src/task1/tools/make_split.py`（分层切分）。
