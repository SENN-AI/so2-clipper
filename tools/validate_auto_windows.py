"""隔离运行已登记的真实窗口，保存逐窗口回执；不修改生产结果。"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import config
import core
import store

TOLERANCE = .5


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _match(label, record):
    window = record['window']
    bounds = [label['start'], label['end']]
    times = record['hits']
    expected = sorted(label['expected'])
    if (record['status'] != 'complete' or record.get('coverage') != bounds
            or any(window.get(k) != label[k] for k in ('profile', 'start', 'end'))
            or any(record['identity'].get(k) != label[k] for k in ('size', 'mtime_ns'))
            or times != [e['ts'] for e in record['events']]
            or any(not bounds[0] <= t < bounds[1] for t in times + expected)
            or label['mode'] not in ('spectator', 'personal')):
        raise ValueError(f"窗口未完整扫描或与标注不一致：{label['id']}")
    views = {v['id']: v['mode'] for v in record['perspective']['views']}
    remaining, extra, pairs = list(expected), [], []
    for event in sorted(record['events'], key=lambda e: e['ts']):
        ts = event['ts']
        mode = views.get(event['view_id'])
        ref = next((t for t in remaining if abs(t - ts) <= TOLERANCE), None)
        if mode != label['mode'] or ref is None:
            extra.append({'ts': ts, 'mode': mode})
            continue
        pairs.append({'expected': ref, 'actual': ts})
        remaining.remove(ref)
    return {'id': label['id'], 'matches': pairs, 'misses': remaining, 'false_positives': extra,
            'review': [{'ts': r['ts'], 'reason': r['reason']} for r in record['review']]}


def score_windows(labels, records):
    by_id = {r['window']['id']: r for r in records}
    if (not labels or len(by_id) != len(records) or len(labels) != len(records)
            or set(by_id) != {w['id'] for w in labels}):
        raise ValueError('标注和扫描结果的窗口 ID 必须完整且一一对应')
    rows = [_match(w, by_id[w['id']]) for w in labels]
    tp, fn, fp, review = (sum(len(r[k]) for r in rows)
                          for k in ('matches', 'misses', 'false_positives', 'review'))
    return {'status': 'scored', 'tp': tp, 'fn': fn, 'fp': fp, 'review_count': review, 'tolerance_seconds': TOLERANCE,
            'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / (tp + fn) if tp + fn else None,
            'windows': rows}


def _locate(directory, labels):
    sources = {}
    for p in Path(directory).iterdir():
        if p.is_file():
            stat = p.stat()
            sources.setdefault((stat.st_size, stat.st_mtime_ns), []).append(str(p.resolve()))
    for label in labels:
        files = sources.get((label['size'], label['mtime_ns']), [])
        if len(files) != 1:
            raise ValueError(f"未找到唯一匹配的源素材：{label['id']}")
        yield dict(path=files[0], **{k: label[k] for k in ('id', 'profile', 'start', 'end')})


def _scan(windows, root):
    records = []
    for window in windows:
        key = store.digest(window['id'])[:20]
        cfg = config.load_config(['--video', window['path'], '--identity-mode', 'auto',
                                  '--profile', window.get('profile', 'auto'), '--scan-segments', '1',
                                  '--output-dir', str(root / 'out' / key), '--state-dir', str(root / 'state' / key),
                                  '--rescan'])
        outcome = core.scan_video(window['path'], cfg, start=window.get('start', 0), end=window.get('end'))
        records.append(dict(asdict(outcome), window=window))
        store.atomic_json(root / 'results.json', records)
        print(json.dumps({'id': window['id'], 'status': outcome.status, 'hits': outcome.hits,
                          'review': [r['reason'] for r in outcome.review],
                          'seconds': outcome.stats.get('elapsed_seconds')}, ensure_ascii=False), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--windows')
    source.add_argument('--source-dir')
    source.add_argument('--results')
    parser.add_argument('--labels', help='标注 JSON 数组，每项包含 id、size、mtime_ns、profile、start、end、mode 和 expected 秒数列表')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not args.windows and not args.labels:
        parser.error('--source-dir 或 --results 评分需要提供 --labels')
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        if args.windows and not args.labels:
            records = _scan(_read(args.windows), root)
            return int(not records or any(r['status'] != 'complete' for r in records))
        labels = _read(args.labels)
        if args.results:
            records = _read(args.results)
        else:
            windows = _read(args.windows) if args.windows else list(_locate(args.source_dir, labels))
            records = _scan(windows, root)
        score = score_windows(labels, records)
    except (OSError, ValueError, TypeError, KeyError) as error:
        store.atomic_json(root / 'score.json', {'status': 'invalid', 'error': str(error)})
        print(f'无法完成窗口核验：{error}', file=sys.stderr)
        return 1
    store.atomic_json(root / 'score.json', score)
    print(json.dumps({k: v for k, v in score.items() if k != 'windows'}))
    return 3 if score['fn'] or score['fp'] else 0


if __name__ == '__main__':
    sys.exit(main())
