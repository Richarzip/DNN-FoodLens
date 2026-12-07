"""Food500Cap export: preserve test references and remove train/test overlap."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def export(dataset, output, seed=42, overwrite=False):
    root = Path(output)
    if 'train' not in dataset or 'test' not in dataset:
        raise ValueError('Expected dataset train and test splits')
    files = ['train.json', 'val.json', 'test.json', 'dedup_report.json']
    if not overwrite and any((root / name).exists() for name in files):
        raise ValueError('Annotations already exist. Use a new --output or --overwrite to rebuild.')
    (root / 'images').mkdir(parents=True, exist_ok=True)
    splits = {}
    test_hashes = set()
    removed_hashes = set()
    report = {'policy': 'Keep test; remove matching RGB pixels from train before validation split',
              'seed': seed, 'input_rows': {}, 'within_split_merged_rows': {},
              'removed_train_rows': 0, 'removed_train_unique_images': 0}
    for split in ['test', 'train']:
        merged = {}
        total = duplicates = 0
        for row in dataset[split]:
            total += 1
            if total % 500 == 0:
                print(f'{split}: processed {total} rows', flush=True)
            caption = row['caption']
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f'Empty caption at {split} row {total}')
            # EXIF warnings do not imply pixel decoding failed. Decode errors
            # propagate instead of silently dropping broken samples.
            im = row['image'].convert('RGB')
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            if split == 'train' and digest in test_hashes:
                report['removed_train_rows'] += 1
                removed_hashes.add(digest)
                continue
            if split == 'test':
                test_hashes.add(digest)
            if digest not in merged:
                name = 'images/' + digest + '.png'
                destination = root / name
                # Validate an existing file before reusing an interrupted export.
                valid = False
                if destination.exists():
                    from PIL import Image
                    try:
                        with Image.open(destination) as previous:
                            rgb = previous.convert('RGB')
                            valid = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest() == digest
                    except (OSError, ValueError):
                        pass
                if not valid:
                    temp = destination.with_suffix('.tmp')
                    im.save(temp, format='PNG')
                    temp.replace(destination)
                merged[digest] = {'image': name, 'captions': []}
            else:
                duplicates += 1
            if caption not in merged[digest]['captions']:
                merged[digest]['captions'].append(caption)
        report['input_rows'][split] = total
        report['within_split_merged_rows'][split] = duplicates
        splits[split] = list(merged.values())
    if not splits['test'] or len(splits['train']) < 2:
        raise ValueError('Need nonempty test and at least two non-overlapping training images')
    random.Random(seed).shuffle(splits['train'])
    n = max(1, round(len(splits['train']) * .1))
    splits['val'], splits['train'] = splits['train'][:n], splits['train'][n:]
    groups = [{row['image'] for row in splits[k]} for k in ['train', 'val', 'test']]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise RuntimeError('Internal error: overlapping output splits')
    counts = {k: len(v) for k, v in splits.items()}
    report.update(removed_train_unique_images=len(removed_hashes),
                  removed_train_image_hashes=sorted(removed_hashes), output_images=counts)
    # Only publish annotations once every source row has been processed.
    for name, rows in splits.items():
        write_json(root / (name + '.json'), rows)
    write_json(root / 'dedup_report.json', report)
    print(f'Removed {len(removed_hashes)} unique training images '
          f"({report['removed_train_rows']} annotation rows) overlapping test.", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overwrite', action='store_true', help='Rebuild existing annotations; keep cached images')
    args = parser.parse_args()
    from datasets import load_dataset
    print('Loading Food500Cap (reuse local cache when available)...', flush=True)
    dataset = load_dataset('advancedcv/Food500Cap', revision=args.revision)
    counts = export(dataset, args.output, args.seed, args.overwrite)
    write_json(Path(args.output) / 'manifest.json', {
        'source': 'advancedcv/Food500Cap', 'revision': args.revision,
        'fingerprints': {k: v._fingerprint for k, v in dataset.items()},
        'seed': args.seed, 'counts': counts, 'dedup_report': 'dedup_report.json'})
    print('Export complete:', counts)


if __name__ == '__main__':
    main()
