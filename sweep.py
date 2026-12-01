import numpy as np, torch
from torch.utils.data import DataLoader
from prepare import build_vocab, compute_stats, FoodDataset
from train import NutritionNet
import sys

dev = "cuda" if torch.cuda.is_available() else "cpu"
tag = sys.argv[1] if len(sys.argv) > 1 else "F1_layer4"
ck = torch.load(f"runs/{tag}/best.pt", map_location=dev, weights_only=False)
vocab = build_vocab()
stats = ck.get("stats") or compute_stats()
model = NutritionNet(ck["num_classes"], pretrained=False)
model.load_state_dict(ck["state_dict"])
model.to(dev).eval()

loader = DataLoader(FoodDataset("val", vocab, stats), batch_size=64, num_workers=0)
P, Y = [], []
with torch.no_grad():
    for b in loader:
        logits, _, _ = model(b["pixel"].to(dev))
        P.append(logits.sigmoid().cpu())
        Y.append(b["labels"])
P = torch.cat(P)
Y = torch.cat(Y) > 0.5

print(f"{'thr':>5} {'P':>6} {'R':>6} {'F1':>6} {'avg_pred':>9}")
best = (-1.0, 0.0)
for t in np.arange(0.30, 0.91, 0.02):
    pred = P > t
    tp = (pred & Y).sum().item()
    fp = (pred & ~Y).sum().item()
    fn = (~pred & Y).sum().item()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    if f1 > best[0]:
        best = (f1, t)
    print(f"{t:5.2f} {p:6.3f} {r:6.3f} {f1:6.3f} {pred.sum(1).float().mean():9.2f}")
print(f"best thr={best[1]:.2f}  f1={best[0]:.4f}")