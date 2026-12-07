"""离线评测 CLI：读 predict.py 输出的 preds.json，算出报告里的数字。

    python predict.py --out preds.json          # 506 张，约 25 s
    python eval.py --preds preds.json           # 复现 F1 / MSE / wMAE

指标口径与 train_cascade.py 里的 evaluate() 完全一致：
  F1   : 原料名字集合的 micro-F1（阈值已经在上游定死，这里只算）
  wMAE : 所有真实原料项的克数误差均值，缺项按整份克数计错
  MSE  : 5 个总量字段各自 MSE 再取平均
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from metrics import mse_report, micro_f1
from prepare import TOTAL_KEYS, load_records, norm


def load_preds(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {Path(r["image"]).name: r["prediction"] for r in rows}


def name_sets(rec):
    return {norm(i["name"]) for i in rec["items"]}


def weight_map(rec):
    """重名原料合并成一份（数据集里同一盘内重名记录为 0，防御性写法）。"""
    m = {}
    for i in rec["items"]:
        m[norm(i["name"])] = m.get(norm(i["name"]), 0.0) + float(i["weight_g"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds.json")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()

    preds = load_preds(a.preds)
    recs = load_records(a.split)
    missing = [r["image"] for r in recs if Path(r["image"]).name not in preds]
    if missing:
        raise SystemExit(f"preds 里缺 {len(missing)} 张，例如 {missing[0]}")

    P, T, w_err, w_err_hit, pred_raw, true_raw = [], [], [], [], [], []
    for r in recs:
        pred = preds[Path(r["image"]).name]
        true = r["target"]
        ps, ts = name_sets(pred), name_sets({"items": true["items"]})
        P.append(ps)
        T.append(ts)

        pm, tm = weight_map(pred), weight_map({"items": true["items"]})
        for name, w in tm.items():
            w_err.append(abs(pm.get(name, 0.0) - w))   # 漏检按整份克数计错
            if name in pm:
                w_err_hit.append(abs(pm[name] - w))    # 只算命中项
        pred_raw.append([pred[k] for k in TOTAL_KEYS])
        true_raw.append([true[k] for k in TOTAL_KEYS])

    f1 = micro_f1(P, T)
    rep = mse_report(pred_raw, true_raw)
    w_mae = float(np.mean(w_err)) if w_err else 0.0
    w_mae_hit = float(np.mean(w_err_hit)) if w_err_hit else 0.0
    avg_items = np.mean([len(s) for s in P])

    print(f"split      : {a.split}  ({len(recs)} 张)")
    print(f"F1         : {f1['f1']:.4f}   P {f1['p']:.4f}  R {f1['r']:.4f}"
          f"  (tp {f1['tp']} fp {f1['fp']} fn {f1['fn']})")
    print(f"wMAE       : {w_mae:.2f} g（系统输出口径：漏检算整份错）")
    print(f"wMAE@hit   : {w_mae_hit:.2f} g（只算识别命中项）")
    print(f"MSE        : {rep['mse']:.1f}   MAE {rep['mae']:.2f}")
    print("per-field  : " + "  ".join(f"{k} {v}" for k, v in rep["per_field"].items()))
    print(f"平均原料数 : {avg_items:.2f}（预测）")

    # 与实验记录里的 area_l4 对照，一眼看出复现是否成功
    REF = {"f1": 0.4298, "mse": 3056.3, "w_mae_hit": 29.51}
    print("\n参考（runs_cascade/area_l4）: " +
          f"F1 {REF['f1']}  MSE {REF['mse']}  wMAE@hit {REF['w_mae_hit']}")
    print("偏差: " +
          f"F1 {f1['f1'] - REF['f1']:+.4f}  MSE {rep['mse'] - REF['mse']:+.1f}  "
          f"wMAE@hit {w_mae_hit - REF['w_mae_hit']:+.2f}")


if __name__ == "__main__":
    main()
