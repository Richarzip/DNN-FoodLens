import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import json, time, math
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

MODEL = r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"
DATA = Path(r"D:\FoodLens\data\n5k")
OUT = Path(r"D:\FoodLens\src\task2\lora\ckpt")
PROMPT = "列出这道菜里的每样食材及其克数，并给出总重量、总热量、蛋白质、脂肪、碳水。只输出 JSON。"

EPOCHS, BATCH, ACCUM, LR = 2, 1, 8, 2e-4
LOG_EVERY, SAVE_EVERY = 10, 50


class N5KDataset(Dataset):
    def __init__(self, split):
        self.rows = [json.loads(l) for l in (DATA / f"annotations/{split}.jsonl")
                     .read_text(encoding="utf-8").splitlines()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rec = self.rows[i]
        img = Image.open(DATA / rec["image"]).convert("RGB")
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        p_text = proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        f_text = proc.apply_chat_template(
            [user, {"role": "assistant", "content": rec["target_text"]}],
            tokenize=False, add_generation_prompt=False)
        ep = proc(text=[p_text], images=[img], return_tensors="pt")
        ef = proc(text=[f_text], images=[img], return_tensors="pt")
        ids = ef["input_ids"][0]
        L = 0
        for a, b in zip(ep["input_ids"][0].tolist(), ids.tolist()):
            if a != b:
                break
            L += 1
        labels = ids.clone()
        labels[:L] = -100
        return {"ids": ids, "labels": labels,
                "pixel_values": ef["pixel_values"][0],
                "grid": ef["image_grid_thw"][0],
                "mm": ef["mm_token_type_ids"][0]}


def collate_one(batch):          # batch 恒为 1，直接取出来
    d = batch[0]
    return {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map={"": 0})
for p in model.model.visual.parameters():
    p.requires_grad = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"))
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

train_dl = DataLoader(N5KDataset("train"), batch_size=1, shuffle=True,
                      collate_fn=collate_one, num_workers=0)
val_dl = DataLoader(N5KDataset("val"), batch_size=1, shuffle=False,
                    collate_fn=collate_one, num_workers=0)

trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
total_steps = math.ceil(len(train_dl) / ACCUM) * EPOCHS
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=LR, total_steps=total_steps, pct_start=0.03)
print(f"total optimizer steps: {total_steps}")


def forward_loss(b):
    out = model(
        input_ids=b["ids"].to("cuda"),
        attention_mask=(b["ids"] != proc.tokenizer.pad_token_id).long().to("cuda"),
        pixel_values=b["pixel_values"].to("cuda", torch.bfloat16),
        image_grid_thw=b["grid"].to("cuda"),
        mm_token_type_ids=b["mm"].to("cuda"),
        labels=b["labels"].to("cuda"))
    return out.loss


def eval_loss(dl, n=32):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i, b in enumerate(dl):
            if i >= n:
                break
            tot += forward_loss(b).item()
            cnt += 1
    model.train()
    return tot / cnt


step, best = 0, float("inf")
for epoch in range(EPOCHS):
    t0 = time.time()
    for i, b in enumerate(train_dl):
        loss = forward_loss(b) / ACCUM
        loss.backward()
        if (i + 1) % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % LOG_EVERY == 0:
                print(f"ep{epoch} step {step}/{total_steps} loss {loss.item()*ACCUM:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} "
                      f"vram {torch.cuda.max_memory_allocated()/2**30:.2f}G "
                      f"{time.time()-t0:.0f}s")
            if step % SAVE_EVERY == 0:
                model.save_pretrained(OUT / f"step{step}")
    v = eval_loss(val_dl)
    print(f"epoch {epoch} done | val loss {v:.4f} | 用时 {(time.time()-t0)/60:.1f} min")
    model.save_pretrained(OUT / f"epoch{epoch}_val{v:.4f}")
    if v < best:
        best = v
        model.save_pretrained(OUT / "best")
        print("  ^ 新最优，已存 ckpt/best")
