import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import json, time, torch
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

MODEL = r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"
DATA = Path(r"D:\FoodLens\data\n5k")
PROMPT = "列出这道菜里的每样食材及其克数，并给出总重量、总热量、蛋白质、脂肪、碳水。只输出 JSON。"

proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer

# ---------- 1. 加载模型 ----------
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map={"": 0})

# ---------- 2. 冻住视觉塔 ----------
for p in model.model.visual.parameters():
    p.requires_grad = False

# ---------- 3. 挂 LoRA ----------
cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()

# ---------- 4. 训练模式开关 ----------
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.train()

# ---------- 5. 造一条样本 ----------
rec = json.loads((DATA / "annotations/train.jsonl").read_text(encoding="utf-8").splitlines()[0])
img = Image.open(DATA / rec["image"]).convert("RGB")
user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
prompt_text = proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
full_text = proc.apply_chat_template(
    [user, {"role": "assistant", "content": rec["target_text"]}],
    tokenize=False, add_generation_prompt=False)

enc_p = proc(text=[prompt_text], images=[img], return_tensors="pt")
enc_f = proc(text=[full_text], images=[img], return_tensors="pt")
ids = enc_f["input_ids"]
L = 0
for a, b in zip(enc_p["input_ids"][0].tolist(), ids[0].tolist()):
    if a != b:
        break
    L += 1
labels = ids.clone()
labels[:, :L] = -100
print("seq:", ids.shape, "| 计入 loss 的 token:", (labels != -100).sum().item())

# ---------- 6. 单步训练 ----------
dev = "cuda"
out = model(
    input_ids=ids.to(dev),
    attention_mask=enc_f["attention_mask"].to(dev),
    pixel_values=enc_f["pixel_values"].to(dev, torch.bfloat16),
    image_grid_thw=enc_f["image_grid_thw"].to(dev),
    mm_token_type_ids=enc_f["mm_token_type_ids"].to(dev),   # ← 新增
    labels=labels.to(dev),
)
loss = out.loss
print("loss:", loss.item())
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(
    [p for p in model.parameters() if p.requires_grad], 1.0)
print(f"grad norm: {norm.item():.4f}")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
opt.step()
print(f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
