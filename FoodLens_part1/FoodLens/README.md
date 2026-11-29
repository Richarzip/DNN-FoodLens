# FoodLens 任务一

项目实现两种结构：ResNet18 全局特征 + GRU，以及 ResNet18 的 7×7 网格特征 + Transformer 编码器 + Transformer 解码器。两个解码网络独立实现并从头训练，共享相同的预训练图像骨干设置。默认生成英文，与数据标注一致。

## 快速开始

使用 Python 3.10 或更高版本。在此 README 所在目录打开终端，建议建立独立虚拟环境。GPU 训练先根据 https://pytorch.org/get-started/locally/ 安装匹配驱动的 PyTorch/torchvision，然后安装其余依赖：

```bash
pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4
python -m foodlens.prepare --output data
python -m foodlens train --train data/train.json --val data/val.json --root data --model gru --checkpoint runs/gru.pt
python -m foodlens train --train data/train.json --val data/val.json --root data --model transformer --checkpoint runs/transformer.pt
python -m foodlens evaluate --data data/test.json --root data --checkpoint runs/gru.pt --output runs/gru_predictions.json
python -m foodlens evaluate --data data/test.json --root data --checkpoint runs/transformer.pt --output runs/transformer_predictions.json
python -m foodlens.service --checkpoint runs/transformer.pt --image your_food.jpg
```

首次运行需联网下载数据、ResNet18 权重和 WordNet。数据较大，预留磁盘空间。训练默认20轮、batch size 32、AdamW学习率0.0003、梯度裁剪1，按验证损失选择最佳权重。显存不足加 `--batch-size 8`；可用 `--epochs 1` 检查全流程。`--seed 42` 控制随机种子，但不同设备不保证逐位一致。`--no-pretrained` 仅供离线冒烟检查：其随机CNN仍冻结，不能用于正式实验。

## 数据准备与评估口径

使用题图指定的 https://huggingface.co/datasets/advancedcv/Food500Cap ，读取 image、caption 字段。保留其 train/test 划分，训练部分按图片划出10%验证集。使用RGB像素哈希合并完全相同图片的描述，检测训练测试交叉时中止；近重复照片仍需另外审查。`--revision` 可指定数据仓库提交版本；导出记录版本、数据指纹、数量和种子。该镜像不应被默认视作与作者原仓库数量完全一致。

也可直接准备JSON列表：`[{"image":"images/001.png","captions":["A plate of rice."]}]`。image相对于 `--root`。同图的多个参考必须在同一记录中，训练、验证、测试不得交叉。仅训练集构建词表；小写、词语与标点分词；正文最多62个token，低频词映射UNK。图像缩放224×224并使用ImageNet归一化。CNN冻结且固定BatchNorm统计量。

三个指标为无平滑的语料级BLEU-4、NLTK METEOR、rouge-score ROUGE-L F1。多参考ROUGE取最大值，METEOR按NLTK多参考实现；输出数值为0–1口径。ROUGE启用词干化；这些具体实现不等同所有COCO评测工具，不能直接与不同口径论文分数对比。评估保存逐图caption、references及metrics JSON；训练输出最优权重和逐轮loss JSON。数据默认英文，不应直接套用本分词和指标处理中文。

## 文件与后续接口

- `foodlens/core.py`：数据、两个模型、训练和批量评估；命令入口为 `python -m foodlens`。
- `foodlens/prepare.py`：Hugging Face 导入与按图片划分。
- `foodlens/service.py`：无需参考描述的单图预测，统一服务入口。
- `foodlens/interfaces.py`：任务二、三的数据类型和扩展协议。

任务二实现 `DietProvider.predict(image, caption) -> DietRecord`。`DietRecord` 包含items(name, weight_g)、total_weight_g、total_calories_kcal及三大营养素。返回真实估计，不使用任务一描述凭空填营养数值。可直接复用 `Captioner.cnn` 获取卷积网格，或 `encode(images)` 复用编码器输出：GRU 为 [1,B,256] 初始状态，Transformer 为 [B,49,256] 视觉记忆；`decode(memory, token_ids)` 返回下一词分布的logits。任务二需另建适合JSON输出的词表、长度及训练目标，不直接使用任务一的短句词表。

任务三实现 `JudgeProvider.evaluate(image, caption, references) -> dict`。评审获得原始图片路径，便于多模态评分。调用示例：

```python
from foodlens.service import CaptionService
service = CaptionService('runs/gru.pt')
result = service.run('food.jpg', diet=my_diet_provider,
                     judge=my_judge_provider, references=['A plate of rice.'])
```

不传插件时仅输出caption，不伪造任务二/三结果。`CaptionResult.to_dict()` 可序列化为JSON，供网页或其他进程调用。任务三若做强化学习，可用 `model.sample(images)` 获得采样token和保留梯度的log probabilities，结合 `RewardProvider` 的奖励及贪心baseline实现SCST；已预留此训练接口，但本项目未实现强化学习训练器。任务三若做单图营养估计，可复用DietProvider。

## 验证与限制

交付包不含完整数据和训练后权重，也不报告未经训练的成绩。正式使用前应先完成小样本过拟合，再训练全量数据；模型选取只使用验证集。建议用42、43、44三个种子重复对比。只有来自可信来源的检查点才应加载。
