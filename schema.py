"""任务二的输出契约：所有模型都必须产出这 6 个键。

这里只做"格式"：组装、截断、校验、序列化。
具体模型怎么算出 items/totals，由 predictors.py 里的适配器负责。
"""
import json

SCHEMA_KEYS = ("items", "total_weight_g", "total_calories_kcal",
               "protein_g", "fat_g", "carbohydrate_g")


def to_record(items, totals, clamp=True):
    """items=[(名称, 克数)]，totals=[重量, 热量, 蛋白, 脂肪, 碳水] → Schema dict。

    clamp: 总量在 0 处截断。回归头没有正值约束，test 上约 3%~25% 的样本会出负数。
    """
    vals = [round(float(v), 1) for v in totals]
    if clamp:
        vals = [max(0.0, v) for v in vals]      # 截断后 -0.0 会变成 0.0
    return {
        "items": [{"name": n, "weight_g": round(float(g), 1)} for n, g in items],
        "total_weight_g": vals[0],
        "total_calories_kcal": vals[1],
        "protein_g": vals[2],
        "fat_g": vals[3],
        "carbohydrate_g": vals[4],
    }


def validate_record(rec):
    """不合格直接抛错，别让脏数据进 JSON。"""
    assert tuple(rec.keys()) == SCHEMA_KEYS, f"键不对/顺序不对: {list(rec.keys())}"
    assert rec["items"], "items 不能为空"
    for it in rec["items"]:
        assert set(it) == {"name", "weight_g"}, f"item 字段不对: {it}"
        assert isinstance(it["name"], str) and it["name"], f"名称不对: {it}"
        assert isinstance(it["weight_g"], (int, float)) and not isinstance(it["weight_g"], bool), \
            f"克数类型不对: {it}"
        assert it["weight_g"] > 0, f"克数必须为正: {it}"
    for k in SCHEMA_KEYS[1:]:
        v = rec[k]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{k} 不是数字: {v}"
        assert v >= 0, f"{k} 为负: {v}"


def record_to_text(rec):
    """紧凑序列化：文本指标（BLEU/ROUGE）必须和 target_text 用同一种写法。"""
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
