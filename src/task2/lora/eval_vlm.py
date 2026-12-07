"""VLM 评测（零样本 / LoRA 共用同一份代码，只换权重）。

    python lora\eval_vlm.py --adapter none            --out temp\b0.json
    python lora\eval_vlm.py --adapter lora\ckpt\best  --out temp\b1.json

为什么要共用：B0 和 B1 必须走完全相同的 prompt / 解码参数 / 解析规则，
否则两行数字不可比。这个脚本用 --adapter none 表示不挂 adapter。
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(r"D:\FoodLens")
BASE = (r"D:\FoodLens\_hf\hub\models--Qwen--Qwen3-VL-2B-Instruct"
        r"\snapshots\89644892e4d85e24eaac8bacfd4f463576704203")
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
    """容错解析：去代码块 → 取最外层 {} → 失败则删尾逗号再试。"""
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    cand = s[i:j + 1]
    for t in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            continue
    return None


def norm(x):
    return " ".join(str(x).lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none", help="none 或 adapter 目录")
    ap.add_argument("--n", type=int, default=506)
    ap.add_argument("--out", default="temp/vlm_eval.json")
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    recs = [json.loads(l) for l in (ROOT / "data/annotations/test.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()][:a.n]

    print(f"loading base ... adapter={a.adapter}", flush=True)
    proc = AutoProcessor.from_pretrained(BASE)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    print(f"loaded. VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)

    ok = tp = fp = fn = 0
    se, n_fields = 0.0, 0
    lat, out = [], []
    for k, r in enumerate(recs, 1):
        img = Image.open(ROOT / "data" / r["image"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=a.max_new, do_sample=False)
        lat.append(time.time() - t0)
        reply = proc.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

        pred = extract_json(reply)
        if pred is None:
            out.append({"image": r["image"], "raw": reply[:300]})
            if k % 50 == 0:
                print(f"  {k}/{len(recs)} parse={ok}/{k}", flush=True)
            continue

        ok += 1
        ps = {norm(i.get("name", "")) for i in pred.get("items", []) if isinstance(i, dict)}
        ts = {norm(i["name"]) for i in r["target"]["items"]}
        tp += len(ps & ts)
        fp += len(ps - ts)
        fn += len(ts - ps)
        for key in KEYS:
            try:
                v = float(pred.get(key, 0) or 0)
            except (TypeError, ValueError):
                v = 0.0
            se += (v - float(r["target"][key])) ** 2
        n_fields += len(KEYS)
        out.append({"image": r["image"], "pred": pred, "truth": r["target"]})

        if k == 1:
            print("SAMPLE pred :", json.dumps(pred, ensure_ascii=False)[:260])
            print("SAMPLE truth:", json.dumps(r["target"], ensure_ascii=False)[:260])
        if k % 50 == 0:
            print(f"  {k}/{len(recs)} parse={ok}/{k}", flush=True)

    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    mse = se / n_fields if n_fields else 0.0
    print(f"\nparse {ok}/{len(recs)} = {ok/len(recs):.2%} | item-F1 {F:.4f} (P {P:.3f} R {R:.3f})")
    print(f"MSE {mse:.1f} | latency {sum(lat)/len(lat):.2f} s/img | "
          f"VRAM peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {"adapter": a.adapter, "n": len(recs), "parse_ok": ok,
               "parse_rate": ok / len(recs), "f1": F, "p": P, "r": R, "mse": mse,
               "latency_s": sum(lat) / len(lat), "max_new_tokens": a.max_new}
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    Path(a.out).with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

