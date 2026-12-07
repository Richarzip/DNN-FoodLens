"""加载 Qwen3-VL-2B，确认显存与模块结构。"""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")   # 关掉 hub 内核，走纯 PyTorch 实现
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL = r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"

t0 = time.time()
proc = AutoProcessor.from_pretrained(MODEL)
print(f"processor 载入 {time.time()-t0:.1f}s, image_token='{proc.image_token}'")

t1 = time.time()
kw = {"device_map": {"": 0}}
try:
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, **kw)
except TypeError:
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, **kw)

print(f"model 载入 {time.time()-t1:.1f}s")
print(f"VRAM {torch.cuda.memory_allocated()/2**30:.2f} GB")
print(f"params {sum(p.numel() for p in model.parameters())/1e9:.2f} B")

vis = model.model.visual
print("visual:", type(vis).__name__, "| blocks:", len(vis.blocks))
lm = model.model.language_model
print("layers:", len(lm.layers), "| hidden:", lm.config.hidden_size)
