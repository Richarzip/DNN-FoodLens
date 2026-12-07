import json
import numpy as np
from collections import Counter
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import math
from torch.utils.data import Dataset, DataLoader

_HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "data" / "n5k").is_dir())
DATA_ROOT = ROOT / "data" / "n5k"
TOTAL_KEYS = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
'''
    ['schema_version', 'dish_id', 'image', 'split', 
    'target', 'target_text', 'metadata']
    annotations核心字段
    "target": {
    "items": [{"name": "eggs", "weight_g": 181.0}, ...],
    "total_weight_g": 181.0,
    "total_calories_kcal": 281.5,
    "protein_g": 22.6,
    "fat_g": 19.0,
    "carbohydrate_g": 2.2
    }
'''

def eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

def load_records(split):
    recs = []
    with open(DATA_ROOT / "annotations" / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            single_rec = json.loads(line)
            recs.append(single_rec)
    return recs

# 统一name格式
def norm(name):
    return " ".join(name.lower().split())

def build_vocab():
    freq = Counter()
    for split in ("train", "val"):
        for rec in load_records(split):
            for item in rec["target"]["items"]:
                freq[norm(item["name"])] += 1
    names = sorted(freq)
    name_to_id = {n: i for i, n in enumerate(names)}
    # name_to_id['<unk>'] = len(name_to_id)
    id_to_name = {str(v): k for k, v in name_to_id.items()}
    return {"name_to_id": name_to_id, "id_to_name": id_to_name,
            "freq": dict(freq), "num_classes": len(name_to_id)}

def compute_stats():
    rows = [[rec['target'][k] for k in TOTAL_KEYS]for rec in load_records("train")]
    arr = np.asarray(rows, dtype=np.float64)

    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    return {"mean": mean.tolist(), "std": std.tolist(), "num": int(arr.shape[0])}
                
class FoodDataset(Dataset):
    def __init__(self, split, vocab, stats, root=DATA_ROOT, train_aug=False):
        self.split = split
        self.vocab = vocab
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std  = np.asarray(stats["std"],  dtype=np.float32)
        self.root = root
        self.recs = load_records(split)
        self.unknown = 0

        if train_aug:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        else:
            self.transform = eval_transform()


    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i) -> dict:
        rec = self.recs[i]

        with Image.open(self.root / rec["image"] ) as f:
            image = f.convert('RGB')
            pixel = self.transform(image)

        num_classes = self.vocab["num_classes"]
        labels = torch.zeros(num_classes, dtype=torch.float32)
        weights = torch.zeros(num_classes, dtype=torch.float32)

        for food_info in rec["target"]["items"]:
            food_name = food_info["name"]
            food_weight = food_info["weight_g"]
            food_id = self.vocab["name_to_id"].get(norm(food_name))
            if food_id is None:
                self.unknown += 1
                continue
            labels[food_id] = 1
            weights[food_id] = math.log1p(food_weight)

        raw = np.asarray([rec["target"][k] for k in TOTAL_KEYS], dtype=np.float32)
        total = (raw - self.mean) / self.std

        return {"pixel": pixel, "labels": labels, "weights": weights,
                "totals": torch.from_numpy(total),
                "totals_raw": torch.from_numpy(raw),
                "dish_id": rec["dish_id"]}

if __name__ == "__main__":      
    vocab = build_vocab()
    stats = compute_stats()
    dataset = FoodDataset("train", vocab, stats,train_aug=False)

    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    for k, v in batch.items():
        print(k, tuple(v.shape) if torch.is_tensor(v) else f"len={len(v)}")

    print("类别数/样本:", batch["labels"].sum(1).tolist())
    print("mask 一致:", torch.equal(batch["labels"] > 0, batch["weights"] > 0))
    print("weights 示例:", batch["weights"][0][batch["weights"][0] > 0].tolist())
            




