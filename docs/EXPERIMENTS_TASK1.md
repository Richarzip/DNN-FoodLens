# 任务一实验记录（2026-12-09 起）

任务二见 [`EXPERIMENTS.md`](EXPERIMENTS.md)。本文只记任务一（Food-500 Cap 图像描述），
数字全部来自 `src/task1` 的代码与本地权重，`experiments_task1.csv` 是同一份数据的机器可读版。

## 0. 一句话结论

在**全冻结**协议下，ViT-B/16 的冻结特征明显强于 ResNet18（BLEU-4 +27.5%、CIDEr-D +34.4%，五项指标同向）；
但三条 loss 曲线到 15 轮仍未走平，且 checkpoint 由 500 张验证子集的 BLEU-4 选出，**当前排名只是阶段性结论**。
解冻 1 层的 ViT 是目前最好的一组（test CIDEr-D 0.2434）；把解码从贪心换成 **beam=3, lp=1.0**，同一权重
test CIDEr-D 升到 **0.2714**（+11.5%），代价是 METEOR/ROUGE-L 各降约 0.006/0.012（见 §7）。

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

| 模型 | 协议 | 轮次 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|---|---|---|---|---|
| ResNet18 + GRU | 冻结 | 15 | 0.2851 | 0.1281 | 0.0623 | 0.0282 | 0.1818 | 0.2380 | 0.1525 |
| ResNet18 + Transformer | 冻结 | 15 | 0.2637 | 0.1214 | 0.0589 | 0.0259 | 0.1791 | 0.2352 | 0.1447 |
| ViT-B/16 + Transformer | 冻结 | 15 | 0.2759 | 0.1321 | 0.0675 | 0.0330 | 0.1884 | 0.2480 | 0.1945 |
| ResNet18 + GRU | 解冻 1 | 20 | 0.2731 | 0.1204 | 0.0571 | 0.0255 | 0.1787 | 0.2265 | 0.1420 |
| ResNet18 + Transformer | 解冻 1 | 20 | 0.2644 | 0.1181 | 0.0568 | 0.0254 | 0.1852 | 0.2305 | 0.1528 |
| **ViT-B/16 + Transformer** | 解冻 1 | 20 | 0.2729 | 0.1334 | 0.0700 | **0.0360** | **0.1981** | **0.2480** | **0.2434** |

同一 test 上的参照线：只报最高频词 BLEU-4 ≈ 0.0013；固定一句话 0.0013 / METEOR 0.0610；
随机取他人描述 0.0089 / 0.1271；取同类另一张图的描述 **0.0802**。
即：当前最好模型只有"同类检索"的 45%。

## 4. 结论与解释

1. **解冻对 ResNet 无效，对 ViT 有效**。ResNet 解冻后 val 明显上升（Transformer 0.0219→0.0274，
   GRU 0.0242→0.0268），但 test 反而下降（0.0259→0.0254、0.0282→0.0255）；ViT 解冻后 test 全面上升
   （BLEU-4 0.0330→0.0360 +9.1%，CIDEr-D 0.1945→0.2434 +25.1%，METEOR 0.1884→0.1981）。
   合理解释：ResNet 特征容量小，解冻只是把参数挪到"更像 val"的方向（val 24% 提升没有迁移到 test）；
   ViT 的 86M 参数本来就在 ImageNet 上适配充分，解冻让最后一层 block 真正贴合食物细节。
2. **val 与 test 存在系统差距**：解冻组 val 提升 24%–25%，test 提升 −10%~+9%。val 是从 train 划分出来的，
   test 是官方划分，两者的选点目标不完全一致；用 val BLEU 选点会带来乐观偏差，report 里要单独说明。
3. **特征质量仍是主导**：ViT 对 ResNet+Transformer 的 BLEU-4 提升 27.5%（冻结）/ 41.7%（解冻），
   CIDEr-D 提升 34.4% / 59.3%，五项指标方向一致。
4. **冻结条件下解码器排序反转**：GRU（0.0282）> Transformer（0.0259）；解冻后 Transformer（0.0254）≈ GRU（0.0255），
   而 ViT 上 Transformer 明显更优。说明 Transformer 解码器的 refiner + 交叉注意力需要可训练特征。
5. **旧权重 0.0445 不可直接对比**：那份权重在旧划分（含 106 张泄漏图）上训练 15 轮、由旧版选点逻辑产出，
   与本次 clean 划分 + 全量 val 选点不是同一实验；若要归因，需用同一划分重训一次旧配方。
6. **仍需注意**：BLEU-1 0.26–0.29 而 BLEU-4 只有 0.025–0.036，说明"词对得上、句子结构不对"，
   与"30% 输出以 `a plate of` 开头、菜名命中率 5.9%"的诊断一致。

## 5. 已知问题（写报告时必须交代）

- **未收敛**：三条 loss 到第 15 轮仍在下降；解冻组 ViT 的 val 在**第 20 轮（末轮）**才达到最高
  0.0367，属于"预算不够"而非"已经收敛"。
- **选点噪声大**：500 张子集的 BLEU-4 逐轮波动可达 ±0.005，比模型间差距还大；
  相邻轮次出现 0.0193 → 0.0085 → 0.0242 的跳变。因此"best checkpoint"是噪声高点，test 数字带选择偏差。
  解冻组已改用全量 val（1,977 张）选点，噪声约减半，但仍存在 val-test 差距（见 §4.2）。
- **协议不可混比**：冻结组（clean 划分、15 轮、500 val）与解冻组（clean 划分、20 轮、全量 val）是
  两套超参，跨协议对比只能看方向、不能看小数点后三位。

## 6. 进行中 / 下一步

- 已完成的解冻版本：`unf1_resnet18_transformer`（val 0.0274）、`unf1_resnet18_gru`（val 0.0268）、
  `unf1_vit_transformer`（val 0.0367，末轮仍在涨）
- 建议再试：`unf1_vit_transformer` 跑到 30 轮（当前 20 轮未见平台），或给 ViT 学习率 5e-5 的对照
- 分析项：ViT 的 BLEU-1 与 BLEU-4 落差（词对但结构不变）、模板坍缩是否随解冻缓解

## 7. 解码策略：beam search（2026-12-10）

**动机**：旧的“beam 三指标齐降”结论来自旧权重（ResNet18+Transformer、15 轮）和旧实现，不能迁移。

**协议（先写死，避免拿 test 调参）**：ckpt 固定为 `unf1_vit_transformer.pt`（该 ckpt 本身由贪心 val BLEU 选出）；
beam / lp 只在 val（1,977 张）上扫；test 只跑选中的一组、一次。

表 A　val 1,977 张（9 组）

| beam | lp | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|---|
| 1 | 0.6 / 1.0 / 1.4 | 0.0367 | 0.2000 | 0.2494 | 0.2416 |
| 3 | 0.6 | 0.0368 | 0.1919 | 0.2383 | 0.2869 |
| 3 | 1.0 | 0.0379 | 0.1945 | 0.2385 | **0.2873** |
| 3 | 1.4 | 0.0407 | 0.2030 | 0.2374 | 0.2711 |
| 5 | 0.6 | 0.0339 | 0.1865 | 0.2350 | 0.2776 |
| 5 | 1.0 | 0.0357 | 0.1910 | 0.2363 | 0.2812 |
| 5 | 1.4 | 0.0385 | 0.2024 | 0.2344 | 0.2658 |

表 B　test 4,938 张（贪心 vs 选中的 beam）

| 解码 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| 贪心 | 0.0360 | 0.1981 | 0.2480 | 0.2434 |
| beam=3, lp=1.0 | 0.0369 | 0.1924 | 0.2361 | **0.2714** |

结论：

1. **beam 有效，但幅度小于 val**：test CIDEr-D 0.2434 → 0.2714（+0.0280，+11.5%）；val 上的 +18.9%
   含有“用 val 选 lp”的乐观偏差，报告以 test 为准。
2. **自检通过**：贪心三行（lp 0.6/1.0/1.4）数字完全相同，说明 lp 只在 `_beam` 分支生效。
3. **收益不是靠变长**：test 平均长度 20.9 → 16.4 词，“and” 连用 ≥2 次的比例 31.2% → 6.7%；
   贪心存在 `purple purple purple...` 式退化，beam 修掉了它。代价是 METEOR −0.006、ROUGE-L −0.012。
4. **lp 的方向性**：lp 越大越长（val 平均 15.9 / 16.3 / 19.0 词），BLEU 受益、CIDEr 受损；
   beam=5 反低于 beam=3（搜索越宽越向高频“安全句”收敛）。
5. **采纳** `beam=3, lp=1.0` 作为任务一最终解码配置（目标指标为 CIDEr-D）。

### 附：类名条件化的经验上限（oracle 探针，非模型结果）

把**真实类名**拼到预测前面/后面，同一批 test 预测（beam=3）：

| 输出 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| beam3 原预测 | 0.0369 | 0.1924 | 0.2361 | 0.2714 |
| 类名前缀 | 0.0529 | 0.2575 | 0.2653 | **0.6449** |
| 类名后缀 | 0.0529 | 0.2646 | 0.2435 | 0.6443 |

参照：只输出模板 `a plate of {类名}` 为 CIDEr-D 0.3235；同类随机检索为 0.5830。
这说明 CIDEr-D 的绝大部分方差由“是否说出菜名 + 是否带上模型已生成的细节”决定，
而当前模型的短板正是前者（菜名命中 5.9%）。这也解释了其他组 0.4–0.6 的成绩大概率来自分类/检索式输出。

## 8. 复现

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

# 解码策略（§7）：val 扫 beam/lp，再在 test 上跑选中的一组
python -u -m foodlens evaluate --checkpoint weights\unf1_vit_transformer.pt `
  --data $d\val_clean.json --root $d\train --output $d\preds_val_b3_lp1.0.json `
  --beam-size 3 --length-penalty 1.0
python -u -m foodlens evaluate --checkpoint weights\unf1_vit_transformer.pt `
  --data $d\test.json --root $d\test --output $d\preds_unf1_vit_beam3.json `
  --beam-size 3 --length-penalty 1.0
```

数据切分脚本：`src/task1/tools/make_split.py`（分层切分）。

---

## 9. 上限分析（2026-12-10，不训练）

详见 `docs/TASK1_BEAM_AND_PROBE_2026-12-10.md`，机器可读版 `data/food500cap/task1_summary_2026-12-10.csv`。三条要点：

1. **解码已定**：beam=3 / lp=1.0，test CIDEr 0.2434 → **0.2714**（+11.5%）；
2. **命名是瓶颈**：现模型 + 真类名（字符串拼接）= **0.6449**，+ 预测类名（top-1 45.8%）= **0.4103**；
3. **口径警告**：89.8% 参考含类名、10.2% 不含；不含名组即使 oracle 也只有 0.366，故单参考 CIDEr 不可跨数据集比。

**定位**：这三行是「信息量/上限」分析，不进主表；主表仍是第 3 节的六个纯 image→text 模型。
