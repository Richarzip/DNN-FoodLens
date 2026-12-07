"""DietProvider 适配层：把主模型接进队友的 CaptionService。

用法（队友侧）：

    from foodlens.service import CaptionService
    from diet_provider import NutritionProvider

    svc = CaptionService("weights/transformer.pt")
    provider = NutritionProvider("runs_cascade/area_l4/best.pt",
                                 "runs/F1_e40/vocab.json")
    out = svc.run("dish.jpg", diet=provider)
    # out["diet"] 就是 Schema 字典

注意：任务二的输入只有图像。`caption` 参数是为了满足 `DietProvider` 协议
的签名才保留的，这里不使用——caption 与实际营养之间没有监督关系，用了只会
引入噪声。
"""
import json
from dataclasses import dataclass
from pathlib import Path

# 队友的包在自己目录下；能导入就用它的类型，单独运行时用等价结构
try:
    from foodlens.interfaces import DietRecord, FoodItem
except ImportError:                                        # pragma: no cover
    @dataclass
    class FoodItem:
        name: str
        weight_g: float

    @dataclass
    class DietRecord:
        items: list
        total_weight_g: float
        total_calories_kcal: float
        protein_g: float
        fat_g: float
        carbohydrate_g: float

        def to_dict(self):
            return {
                "items": [{"name": i.name, "weight_g": i.weight_g} for i in self.items],
                "total_weight_g": self.total_weight_g,
                "total_calories_kcal": self.total_calories_kcal,
                "protein_g": self.protein_g,
                "fat_g": self.fat_g,
                "carbohydrate_g": self.carbohydrate_g,
            }


def _thr_from_run(ckpt_path, default=0.64):
    """如果 ckpt 同目录有 result.json，就用它记录的阈值（val 上扫出来的）。"""
    path = Path(ckpt_path).resolve().parent / "result.json"
    if path.exists():
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["thr"])
        except (KeyError, ValueError):
            pass
    return default


class NutritionProvider:
    """实现 `DietProvider.predict(image, caption) -> DietRecord`。"""

    def __init__(self, checkpoint, vocab, thr=None, device="cpu", clamp=True):
        self.checkpoint = str(checkpoint)
        self.vocab = str(vocab)
        self.thr = _thr_from_run(checkpoint) if thr is None else thr
        self.device = device
        self.clamp = clamp
        self._predictor = None                             # 第一次调用才加载权重

    def _ensure(self):
        if self._predictor is None:
            from predictors import CascadePredictor
            self._predictor = CascadePredictor(self.checkpoint, self.vocab,
                                               thr=self.thr, device=self.device,
                                               clamp=self.clamp)
        return self._predictor

    def predict(self, image, caption=None):
        """image: 图片路径；caption: 协议要求但忽略（见模块 docstring）。"""
        rec = self._ensure().predict(str(image))
        return DietRecord(
            items=[FoodItem(it["name"], float(it["weight_g"])) for it in rec["items"]],
            total_weight_g=float(rec["total_weight_g"]),
            total_calories_kcal=float(rec["total_calories_kcal"]),
            protein_g=float(rec["protein_g"]),
            fat_g=float(rec["fat_g"]),
            carbohydrate_g=float(rec["carbohydrate_g"]),
        )


if __name__ == "__main__":
    import sys

    p = NutritionProvider("runs_cascade/area_l4/best.pt", "runs/F1_e40/vocab.json")
    print(json.dumps(p.predict(sys.argv[1]).to_dict(), ensure_ascii=False, indent=2))
