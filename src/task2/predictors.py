"""模型适配层：把不同模型的输出统一成 schema 字典。

约定只有一个方法：predict(image_path) -> dict。
新增基线（captioner→JSON、VLM）时，写一个子类并往 PREDICTORS 里加一行即可，
predict.py / 校验 / 批量 / 评测都不用改。
"""
import json
from pathlib import Path

import torch
from PIL import Image

from prepare import eval_transform
from schema import to_record


class BasePredictor:
    """所有预测器的公共契约。"""

    name = "base"

    def predict(self, image_path: str) -> dict:
        raise NotImplementedError


class MultiHeadPredictor(BasePredictor):
    """三头模型：156 类多标签 + 每类 log1p(克数) + 5 个标准化总量。"""

    name = "multihead"

    def __init__(self, ckpt, vocab, thr=0.6, device="cpu", clamp=True):
        from train import NutritionNet       # 延迟导入：跑别的基线时不必加载训练模块

        state = torch.load(ckpt, map_location=device, weights_only=True)
        self.vocab = json.loads(Path(vocab).read_text(encoding="utf-8"))
        self.id_to_name = {int(k): v for k, v in self.vocab["id_to_name"].items()}

        self.model = NutritionNet(self.vocab["num_classes"], pretrained=False)
        self.model.load_state_dict(state["state_dict"])   # 权重来自 ckpt，不用下载预训练
        if state.get("weight_mode") == "prior":
            self.model.w_prior.copy_(state["w_prior"])
        self.model.to(device).eval()                      # eval() 别漏括号：否则 BN 用 batch 统计量

        stats = state["stats"]
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        self.device = device
        self.thr = thr
        self.clamp = clamp
        self.tf = eval_transform()

    def _decode(self, x):
        """张量 → ([(名称, 克数)], [5 个总量])，三路逆变换都在这里。"""
        with torch.no_grad():
            logits_cls, pred_w, pred_t = self.model(x)

        probs = torch.sigmoid(logits_cls)[0]
        ids = (probs > self.thr).nonzero().flatten().tolist()
        if not ids:                                   # 兜底 top-1，避免空 items
            ids = [int(probs.argmax().item())]

        grams = torch.expm1(pred_w[0, ids]).tolist()  # log1p → 克数
        items = [(self.id_to_name[i], round(g, 1)) for i, g in zip(ids, grams) if g > 0]
        items.sort(key=lambda t: -t[1])               # 按克数降序

        totals = (pred_t[0].cpu() * self.std + self.mean).tolist()   # z → 原单位
        return items, totals

    def predict(self, image_path):
        img = Image.open(image_path).convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        items, totals = self._decode(x)
        return to_record(items, totals, clamp=self.clamp)


class CascadePredictor(BasePredictor):
    """当前主模型：热图读出（peak/area）+ 级联总量头。"""

    name = "cascade"

    def __init__(self, ckpt, vocab, thr=0.64, device="cpu", clamp=True):
        from train_cascade import CascadeNet

        state = torch.load(ckpt, map_location=device, weights_only=True)
        self.vocab = json.loads(Path(vocab).read_text(encoding="utf-8"))
        self.id_to_name = {int(k): v for k, v in self.vocab["id_to_name"].items()}

        self.model = CascadeNet(self.vocab["num_classes"], pretrained=False,
                                cascade=state.get("cascade", True))
        self.model.load_state_dict(state["state"])
        self.model.to(device).eval()

        stats = state["stats"]
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        self.device = device
        self.thr = thr
        self.clamp = clamp
        self.tf = eval_transform()

    def _decode(self, x):
        with torch.no_grad():
            out = self.model(x)
        probs = torch.sigmoid(out["logits"])[0]
        ids = (probs > self.thr).nonzero().flatten().tolist()
        if not ids:
            ids = [int(probs.argmax().item())]
        grams = torch.expm1(out["w"][0, ids]).tolist()
        items = [(self.id_to_name[i], round(g, 1)) for i, g in zip(ids, grams) if g > 0]
        items.sort(key=lambda t: -t[1])
        totals = (out["totals"][0].cpu() * self.std + self.mean).tolist()
        return items, totals

    def predict(self, image_path):
        img = Image.open(image_path).convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        items, totals = self._decode(x)
        return to_record(items, totals, clamp=self.clamp)


# 注册表：新模型写好后在这里加一行
PREDICTORS = {"multihead": MultiHeadPredictor, "cascade": CascadePredictor}
