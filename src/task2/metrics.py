"""任务二评测：实体 F1 + 总量 MSE/MAE + 常数基线。

F1   : 原料名字集合的 micro-F1；预测集合 = 概率 > 0.5 的下标
F1@w : 名字相同且 |pw-tw|/max(tw,1) <= 0.2 才算命中（可删）
MSE  : 5 个总量字段各自算，再取平均，单位是 g / kcal
基线 : 训练集中位数常数预测
"""

import numpy as np

from prepare import TOTAL_KEYS, build_vocab, load_records


def micro_f1(pred_sets, true_sets):
    """List[Set[int]] × List[Set[int]] -> dict(tp, fp, fn, p, r, f1)。"""
    tp = fp = fn = 0
    for p, t in zip(pred_sets, true_sets):
        if not p and not t:          # 两边都空：不计入分母
            continue
        tp += len(p & t)
        fp += len(p - t)
        fn += len(t - p)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "p": P, "r": R, "f1": F}


def micro_f1_weighted(pred_items, true_items, tol=0.2):
    """List[Dict[str, float]] × 同 -> 名字+重量容差版 F1。不需要就删掉。"""
    tp = fp = fn = 0
    for p, t in zip(pred_items, true_items):
        if not p and not t:
            continue
        for name in p.keys() & t.keys():
            if abs(p[name] - t[name]) <= tol * max(t[name], 1.0):
                tp += 1
            else:
                fp += 1
                fn += 1              # 名字对、重量差太远：FP 与 FN 各记一次
        fp += len(p.keys() - t.keys())
        fn += len(t.keys() - p.keys())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "p": P, "r": R, "f1": F}


def mse_report(pred_raw, true_raw):
    """(N,5) × (N,5)，原始单位 -> dict(per_field, mse, mae)。"""
    pred_raw, true_raw = np.asarray(pred_raw, float), np.asarray(true_raw, float)
    assert pred_raw.shape == true_raw.shape, f"形状不一致 {pred_raw.shape} vs {true_raw.shape}"
    err = pred_raw - true_raw
    mse = (err ** 2).mean(0)
    mae = np.abs(err).mean(0)
    return {"per_field": dict(zip(TOTAL_KEYS, mse.round(1).tolist())),
            "mae_per_field": dict(zip(TOTAL_KEYS, mae.round(1).tolist())),
            "mse": float(mse.mean()), "mae": float(mae.mean())}


def baseline_median(train_recs, eval_recs):
    """中位数常数预测 -> (中位数, mse_report)。"""
    tr = np.array([[r["target"][k] for k in TOTAL_KEYS] for r in train_recs])
    ev = np.array([[r["target"][k] for k in TOTAL_KEYS] for r in eval_recs])
    med = np.median(tr, 0)
    return med, mse_report(np.tile(med, (len(ev), 1)), ev)


def denorm(z, stats):
    """标准化预测还原成原始单位：z*std+mean。忘了这步 MSE 会假低。"""
    return np.asarray(z, float) * np.array(stats["std"]) + np.array(stats["mean"])


if __name__ == "__main__":
    vocab, tr, va = build_vocab(), load_records("train"), load_records("val")
    med, rep = baseline_median(tr, va)
    print("classes:", vocab["num_classes"], "median:", med.round(1).tolist())
    print("baseline MSE:", rep["per_field"])
    print("baseline MAE:", rep["mae_per_field"])

    # 自检：完美预测 F1=1，全空 F1=0
    gt = [{i for i in range(vocab["num_classes"])} for _ in va]
    print("perfect F1:", micro_f1(gt, gt)["f1"], "| empty F1:", micro_f1([set()] * len(gt), gt)["f1"])
