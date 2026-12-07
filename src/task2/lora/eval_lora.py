"""LoRA 微调后评测：与零样本完全同口径（同 prompt、同解码参数、同 20 张图）。"""
import json, os, re, time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20

BASE = r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"
ADAPTER = r"D:\FoodLens\src\task2\lora\ckpt\best"
ROOT = Path(r"D:\FoodLens")
KEYS = ["total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g"]

PROMPT = (
    "You are a nutrition assistant. Look at the food photo and output ONLY one JSON object, "
    "no markdown fence, no explanation, with exactly these keys in this order:\n"
    '{"items":[{"name":"<ingredient>","weight_g":<number>}],'
    '"total_weight_g":<number>,"total_calories_kcal":<number>,'
    '"protein_g":<number>,"fat_g":<number>,"carbohydrate_g":<number>}\n'
    "Rules: ingredient names lowercase English; 1-8 items; weights in grams; numbers without units."
)


def extract_json(s):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    try:
        return json.loads(s[i:j + 1]) if i >= 0 and j > i else None
    except json.JSONDecodeError:
        return None


def norm(n):
    return " ".join(str(n).lower().split())


recs = [json.loads(l) for l in (ROOT / "data/annotations/test.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()][:N]

print("loading base + adapter ...", flush=True)
proc = AutoProcessor.from_pretrained(BASE)
base = AutoModelForImageTextToText.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, ADAPTER)
model = model.merge_and_unload()          # 合并进权重，推理更快，结果等价
model.eval()
print(f"loaded. VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)

ok, tp, fp, fn, lat = 0, 0, 0, 0, []
se, n_fields = 0.0, 0
out = []
for k, r in enumerate(recs, 1):
    img = Image.open(ROOT / "data" / r["image"]).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    lat.append(time.time() - t0)
    reply = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    pred = extract_json(reply)
    if pred is None:
        out.append({"image": r["image"], "raw": reply[:300]})
        continue
    ok += 1
    ps = {norm(i.get("name", "")) for i in pred.get("items", []) if isinstance(i, dict)}
    ts = {norm(i["name"]) for i in r["target"]["items"]}
    tp += len(ps & ts); fp += len(ps - ts); fn += len(ts - ps)
    for key in KEYS:
        se += (float(pred.get(key, 0) or 0) - float(r["target"][key])) ** 2
    n_fields += len(KEYS)
    out.append({"image": r["image"], "pred": pred, "truth": r["target"]})
    if k == 1:
        print("SAMPLE pred :", json.dumps(pred, ensure_ascii=False)[:260])
        print("SAMPLE truth:", json.dumps(r["target"], ensure_ascii=False)[:260])

P = tp / (tp + fp) if tp + fp else 0
R = tp / (tp + fn) if tp + fn else 0
F = 2 * P * R / (P + R) if P + R else 0
mse = se / n_fields
print(f"\nparse {ok}/{len(recs)} = {ok/len(recs):.2%} | item-F1 {F:.4f} (P {P:.3f} R {R:.3f})")
print(f"MSE {mse:.1f} | latency {sum(lat)/len(lat):.2f} s/img | VRAM peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
print("\n对照零样本：F1 0.4615 | MSE 26458.4 | 9.03 s/img")
(ROOT / f"temp/lora_{N}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
