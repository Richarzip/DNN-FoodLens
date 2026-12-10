import json, hashlib, pathlib, collections

rows = json.loads(pathlib.Path(r'data\food500cap\train.json').read_text(encoding='utf-8'))

groups = collections.defaultdict(list)
for r in rows:
    groups[r['image'].split('/')[0]].append(r)        # 类别 = 路径前缀

def key(r):                                            # 与 Python 版本无关的确定性排序
    return hashlib.sha1(r['image'].encode('utf-8')).hexdigest()

train, val = [], []
for items in groups.values():
    items.sort(key=key)
    k = max(1, round(len(items) * 0.1))                # 每类 10%，至少 1
    val += items[:k]
    train += items[k:]

assert not {r['image'] for r in train} & {r['image'] for r in val}, 'train/val 重叠'
assert len(train) + len(val) == len(rows), '总数不守恒'
assert len({r['image'].split('/')[0] for r in val}) == len(groups), 'val 未覆盖全部类'

pathlib.Path(r'data\food500cap\val.json').write_text(
    json.dumps(val, ensure_ascii=False, indent=1), encoding='utf-8')
pathlib.Path(r'data\food500cap\train_split.json').write_text(
    json.dumps(train, ensure_ascii=False, indent=1), encoding='utf-8')
print(f'classes={len(groups)} train={len(train)} val={len(val)}')