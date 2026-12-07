"""A 行基线：任务一的 Captioner（ResNet18 + Transformer 编解码）放到任务二上重训。

输入图像 -> 输出 target_text（JSON 串）-> json.loads -> 算 F1 / MSE / 文本指标。
不修改队友的 core.py：只 import 它的 Captioner 和 tokens，位置编码在外部换成 MAX_LEN。

用法：
    python baseline_seq2seq.py --epochs 30                 # 正式跑
    python baseline_seq2seq.py --epochs 1 --limit 32       # 冒烟
    python baseline_seq2seq.py --dump runs_seq2seq/capjson # 顺带导出 core.py 能吃的 caption json
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = next(p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents] if (p / "src" / "task1").is_dir())
sys.path.insert(0, str(ROOT / "src" / "task1"))  # 任务一的包（改进版）

from foodlens.core import Captioner, tokens            # noqa: E402
from foodlens.metrics import evaluate as text_eval     # noqa: E402
from metrics import micro_f1, mse_report               # noqa: E402
from prepare import DATA_ROOT, TOTAL_KEYS, load_records  # noqa: E402

MAX_LEN = 384          # target_text 的 p95 是 210、max 343，留余量
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- 数据
def build_vocab(records):
    c = Counter(t for r in records for t in tokens(r["target_text"]))
    words = sorted(t for t, n in c.items() if n >= 2)
    return {w: i for i, w in enumerate(["<pad>", "<bos>", "<eos>", "<unk>"] + words)}


class JsonCaption(Dataset):
    """和队友 Data 类同构，只是把 caption 换成 target_text，长度上限 384。"""

    def __init__(self, records, vocab, train=False):
        self.records = records
        self.vocab = vocab
        tf = [transforms.Resize((224, 224))]
        if train:
            tf += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(.2, .2, .2)]
        self.tf = transforms.Compose(tf + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(DATA_ROOT / r["image"]) as im:
            x = self.tf(im.convert("RGB"))
        ids = [1] + [self.vocab.get(t, 3) for t in tokens(r["target_text"])[:MAX_LEN]] + [2]
        return x, torch.tensor(ids)


def collate(batch):
    x, y = zip(*batch)
    return torch.stack(x), nn.utils.rnn.pad_sequence(y, batch_first=True, padding_value=0)


# ---------------------------------------------------------------- 解码
def detok(ts):
    """把 token 拼回字符串：标点不前置空格，避免出现 `23 . 0`。"""
    s = ""
    for t in ts:
        if not s:
            s = t
        elif t in ',:}])."':
            s += t
        elif s[-1] in '{["(.' or s[-1] == '-':
            s += t
        else:
            s += " " + t
    return s


@torch.no_grad()
def greedy(model, x, max_len=MAX_LEN + 1):
    """队友的 generate 写死 63 步，这里自己实现一个可到 384 步的贪心。"""
    m = model.encode(x)
    y = torch.ones(x.size(0), 1, dtype=torch.long, device=x.device)
    done = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    for _ in range(max_len):
        logits = model.decode(m, y)[:, -1].clone()
        logits[:, [0, 1, 3]] = -float("inf")
        nxt = logits.argmax(-1)
        nxt[done] = 2
        done |= nxt.eq(2)
        y = torch.cat([y, nxt[:, None]], 1)
        if done.all():
            break
    return y


# ---------------------------------------------------------------- 训练
def run_epoch(model, loader, opt, device, train=True):
    model.train(train)
    total = count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if train:
            opt.zero_grad(set_to_none=True)
        logits = model(x, y[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           y[:, 1:].reshape(-1), ignore_index=0, reduction="sum")
        n = y[:, 1:].ne(0).sum().item()
        if train:
            (loss / max(n, 1)).backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
        total += loss.item()
        count += n
    return total / max(count, 1)


def save_ckpt(payload, path):
    tmp = path.with_name(path.name + f".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------- 评测
def parse_pred(text):
    """把生成的串还原成 (items, totals)；任何不合法都返回 None。"""
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
        return None
    items = []
    for d in obj["items"]:
        if not isinstance(d, dict):
            return None
        name, w = d.get("name"), d.get("weight_g")
        if not isinstance(name, str) or not isinstance(w, (int, float)):
            return None
        items.append((name.strip().lower(), float(w)))
    try:
        totals = [float(obj[k]) for k in TOTAL_KEYS]
    except (KeyError, TypeError, ValueError):
        return None
    return items, totals


def evaluate_fn(model, loader, inv, recs, medians, device):
    model.eval()
    preds = []
    t0 = time.time()
    for x, _ in loader:
        y = greedy(model, x.to(device))
        for j, row in enumerate(y.tolist()):
            ids = row[1:]
            if 2 in ids:
                ids = ids[:ids.index(2)]
            preds.append(detok([inv[i] for i in ids if i in inv]))
    truth = np.array([[float(r["target"][k]) for k in TOTAL_KEYS] for r in recs])
    pred_sets, true_sets, pred_raw, parsed = [], [], [], []
    rows = []
    for text, r in zip(preds, recs):
        true_sets.append({it["name"] for it in r["target"]["items"]})
        got = parse_pred(text)
        if got is None:                     # 解析失败：F1 记空集，总量填中位数基线
            pred_sets.append(set())
            pred_raw.append(list(medians))
        else:
            pred_sets.append({n for n, _ in got[0]})
            pred_raw.append(got[1])
            parsed.append((got[1], [float(r["target"][k]) for k in TOTAL_KEYS]))
        rows.append({"caption": text, "references": [r["target_text"]], "parsed": got is not None})

    out = {"parse_rate": round(len(parsed) / len(recs), 4),
           "f1": micro_f1(pred_sets, true_sets),
           "mse_failed_as_median": mse_report(np.array(pred_raw), truth),
           "sec": round(time.time() - t0, 1), "n": len(recs)}
    m = text_eval(rows)
    out.update({k: round(float(m[k]), 4) for k in ("BLEU-4", "METEOR", "ROUGE-L")})
    if parsed:                              # 只看能解析的样本，避免被中位数基线拉平
        out["mse_parsed_only"] = mse_report(np.array([x for x, _ in parsed]),
                                            np.array([y for _, y in parsed]))
    return out, rows


def dump_caption_json(records_by_split, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, recs in records_by_split.items():
        rows = [{"image": r["image"], "captions": [r["target_text"]]} for r in recs]
        (out_dir / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("导出了", ", ".join(f"{k}.json" for k in records_by_split), "->", out_dir)


# ---------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--unfreeze", type=int, choices=[0, 1, 2], default=1,
                   help="解冻 CNN 最后几块：0 全冻 / 1 只解 pretrained layer4 / 2 layer3+4")
    p.add_argument("--limit", type=int, default=0, help="只用前 N 条训练样本，冒烟用")
    p.add_argument("--tag", default="seq2seq")
    p.add_argument("--dump", default="", help="另外导出 caption json 的目录")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    tr, va, te = (load_records(s) for s in ("train", "val", "test"))
    if a.dump:
        dump_caption_json({"train": tr, "val": va, "test": te}, ROOT / a.dump)
        return
    if a.limit:
        tr = tr[:a.limit]

    vocab = build_vocab(tr)
    inv = {i: w for w, i in vocab.items()}
    medians = np.median([[float(r["target"][k]) for k in TOTAL_KEYS] for r in tr], 0)
    print(f"train {len(tr)} val {len(va)} test {len(te)} vocab {len(vocab)} medians {medians.round(1).tolist()}")

    model = Captioner(len(vocab), "transformer", pretrained=True).to(device)
    model.pos = nn.Embedding(MAX_LEN + 1, model.out.in_features).to(device)  # 65 -> 385
    model.configure_finetuning(a.unfreeze)      # 0 全冻 / 1 layer4 / 2 layer3+4
    params = [q for q in model.parameters() if q.requires_grad]
    print("trainable:", sum(q.numel() for q in params))
    opt = torch.optim.AdamW([
        {"params": [q for n, q in model.named_parameters() if n.startswith("cnn.") and q.requires_grad], "lr": 3e-5},
        {"params": [q for n, q in model.named_parameters() if not n.startswith("cnn.") and q.requires_grad], "lr": a.lr},
    ])

    loaders = [DataLoader(JsonCaption(r, vocab, train=(i == 0)), batch_size=a.batch,
                          shuffle=(i == 0), collate_fn=collate, num_workers=a.workers)
               for i, r in enumerate([tr, va])]
    run_dir = ROOT / "runs_seq2seq" / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(a) | {"max_len": MAX_LEN, "vocab": len(vocab)},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")

    best, stale, history = float("inf"), 0, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tl = run_epoch(model, loaders[0], opt, device, True)
        vl = run_epoch(model, loaders[1], opt, device, False)
        history.append({"epoch": ep, "train_loss": round(tl, 4), "val_loss": round(vl, 4),
                        "sec": round(time.time() - t0, 1)})
        print(history[-1], flush=True)
        if vl < best:
            best = vl
            save_ckpt({"state": model.state_dict(), "vocab": vocab, "kind": "transformer",
                       "max_len": MAX_LEN, "epoch": ep, "val_loss": vl}, run_dir / "best.pt")
            stale = 0
        else:
            stale += 1
            if stale >= a.patience:
                print("early stop @", ep, flush=True)
                break

    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["state"])
    test_loader = DataLoader(JsonCaption(te, vocab), batch_size=a.batch, shuffle=False,
                             collate_fn=collate, num_workers=a.workers)
    res, rows = evaluate_fn(model, test_loader, inv, te, medians, device)
    res.update(tag=a.tag, epoch=ck["epoch"], val_loss=ck["val_loss"])
    (run_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "preds.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
