import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import json
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor

MODEL = r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"
DATA = Path(r"D:\FoodLens\data\n5k")
PROMPT = "列出这道菜里的每样食材及其克数，并给出总重量、总热量、蛋白质、脂肪、碳水。只输出 JSON。"
MAX_PIXELS = 224 * 224          # 控制图像 token 数，这里并没有起作用

proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer

# proc.image_processor.size = {"longest_edge": MAX_PIXELS, "shortest_edge": 1}


def build(user_text, image_path, answer=None):
    user = {"role": "user", "content": [
        {"type": "image", "max_pixels": MAX_PIXELS},
        {"type": "text", "text": user_text}]}
    img = Image.open(image_path).convert("RGB")

    prompt_text = proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    ids_p = proc(text=[prompt_text], images=[img], return_tensors="pt")["input_ids"][0]

    if answer is None:
        return ids_p, None
    full_text = proc.apply_chat_template([user, {"role": "assistant", "content": answer}],
                                         tokenize=False, add_generation_prompt=False)
    ids_f = proc(text=[full_text], images=[img], return_tensors="pt")["input_ids"][0]

    # 前缀必须逐 token 一致，否则说明模板边界有歧义
    L = 0
    for a, b in zip(ids_p.tolist(), ids_f.tolist()):
        if a != b:
            break
        L += 1
    labels = ids_f.clone()
    labels[:L] = -100
    return ids_f, labels, L


if __name__ == "__main__":
    recs = [json.loads(l) for l in (DATA / "annotations/train.jsonl").read_text(encoding="utf-8").splitlines()]
    r = recs[0]
    ids, labels, L = build(PROMPT, DATA / r["image"], r["target_text"])
    print("总 token:", len(ids), "| prompt:", L, "| answer:", len(ids) - L)
    print("prompt 末尾:", repr(tok.decode(ids[max(0, L-12):L])))
    print("answer 原文:", tok.decode(ids[L:])[:200])
    print("labels 里 -100 数量:", (labels == -100).sum().item())

    # 统计 100 条的 token 分布，用来定 max_len
    lens = []
    for r in recs[:100]:
        ids, _, _ = build(PROMPT, DATA / r["image"], r["target_text"])
        lens.append(len(ids))
    lens.sort()
    print(f"\n100 条: min {lens[0]}  p50 {lens[50]}  p95 {lens[94]}  max {lens[-1]}")
