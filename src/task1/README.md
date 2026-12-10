# FoodLens 改进版

解压后在本目录运行命令。旧数据和权重不包含在包内，命令使用桌面原项目绝对路径。

## 改动

1. BLEU-4、METEOR、ROUGE-L共用同一个NFKC小写分词器，标点及下划线作为分隔符，不计入token。METEOR保留其自身词干和同义词匹配；ROUGE改为精确token匹配，不再独立词干化。训练词表保持原样，兼容旧权重。
2. `--beam-size 1`保留贪心，3或5启用beam search，使用累计log概率除以((5+生成长度)/6)^alpha排名，EOS计入长度、BOS不计；完成候选不继续扩展。默认alpha=0.6。逐图逐beam实现，速度低于贪心。
3. `--unfreeze-blocks 1`解冻ResNet18 layer4，2解冻layer3和layer4；BatchNorm运行统计量保持冻结，但解冻层参数参与梯度更新。CNN学习率默认1e-5，其他参数1e-4。所谓其他参数包括投影、Transformer视觉编码器及文本解码器。
4. `--init-checkpoint`用于从已有最佳权重微调，复用词表。微调开始前记录原权重验证损失；仅在超过该基线时更新输出权重。优化器重新初始化，不是精确断点恢复。

## PowerShell命令

```powershell
$base = 'D:/OneDrive/桌面/FoodLens任务一/FoodLens'
python -m foodlens evaluate --data "$base/data/val.json" --root "$base/data" --checkpoint "$base/runs/experiment_20261122/transformer.pt" --beam-size 3 --length-penalty 0.6 --output runs/transformer_val_beam3.json
python -m foodlens train --train "$base/data/train.json" --val "$base/data/val.json" --root "$base/data" --model transformer --init-checkpoint "$base/runs/experiment_20261122/transformer.pt" --checkpoint runs/transformer_ft.pt --unfreeze-blocks 1 --encoder-lr 0.00001 --decoder-lr 0.0001 --epochs 5 --batch-size 8
```

GRU实验将模型名与权重文件中的transformer换成gru。微调完成后评估时换成新的runs/transformer_ft.pt。

## 编码器 × 解码器

`foodlens/core.py` 现在是「视觉编码器 × 文本解码器」的组合，组合由两个字符串决定，构造时查表分派，`forward` 里没有分支：

| 组合 | 命令 | 说明 |
|---|---|---|
| ResNet18 + GRU | `--encoder resnet18 --decoder gru`（或 `--model gru`） | 整体表示 + RNN |
| ResNet18 + Transformer | `--encoder resnet18 --decoder transformer`（或 `--model transformer`） | 网格 + 编解码 |
| ViT-B/16 + Transformer | `--encoder vit_b16 --decoder transformer`（或 `--model vit_b16`） | 视觉 Transformer + 编解码 |

- `--model` 是预设别名，`--encoder/--decoder` 用于显式指定组合，二者同用时以显式组合为准；
- 检查点新增 `encoder` / `decoder` / `dim` 三个字段，`predict`/`evaluate`/`service` 按字段重建模型；
- 旧检查点（只有 `cnn.*`、`visual_pos`、`encoder.layers.*` 等键）由 `legacy_state_dict()` 自动迁移键名后 `strict=True` 加载，数值不变；
- ViT-B/16 首轮会从 `download.pytorch.org` 下载约 330 MB 权重，可设 `TORCH_HOME` 指到可写目录；冻结时只训练 `proj`、refiner 与解码器。
- Transformer 组合在解码前保留一层对 memory 的自注意力（`TransformerRefiner`），GRU 组合用 `nn.Identity()` 占位，因此两种组合的结构对比只差这一个模块。


先在验证集对比beam size=1与3，再比较冻结和解冻；最终方案确定后仅在测试集做最终评估，不使用测试集选beam或学习率。当前代码未添加ResNet50及扩大解码器，便于控制算力和对比变量。微调不保证提升；训练/验证损失日志保存在检查点旁。

## 单图与扩展

`python -m foodlens.service --checkpoint runs/transformer_ft.pt --image food.jpg` 默认beam=3。Python接口可用CaptionService(checkpoint, beam_size=1)选择贪心。原任务二DietProvider、任务三JudgeProvider和sample接口保留。

## 验证说明

交付不包含tests目录。改动不覆盖桌面原项目、原权重与原指标。统一口径重算结果如附带，仅是原有贪心预测重评分，不是新模型性能。尚未完成新一轮全量微调或验证集beam优选。
