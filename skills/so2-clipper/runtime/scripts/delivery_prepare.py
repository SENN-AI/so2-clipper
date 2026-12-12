import copy
import json
import subprocess
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import autolayout
import core
import extraction
import media
import review
import store
import workspace
from delivery_models import ClipDecision


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def candidates(entry, cfg) -> list[ClipDecision]:
    """完整视角段内不按 10 秒拆候选；边界仍需 Agent 检查，不能视为已确认回合。"""
    events, views = entry.get('events', []), entry.get('perspective', {}).get('views', [])
    duration = entry.get('media_info', {}).get('duration', 0)
    if not duration:
        return []
    grouped = []
    if views and events:
        candidate_cfg = SimpleNamespace(**vars(cfg))
        candidate_cfg.kill_gap = duration
        try:
            grouped = extraction.group_events(events, candidate_cfg, duration,
                         entry.get('phase', {}).get('intervals', []), views)
        except ValueError:
            pass  # 错位／不完整归属交给下面逐事件候选，不能因此静默漏掉。
    if not grouped:
        times = sorted(set(entry.get('hits', []) + [e['ts'] for e in events]))
        grouped = [{'start': max(0, t - cfg.pre), 'end': min(duration, t + cfg.post),
                    'event_ids': [], 'scan_times': [t], 'actor': None} for t in times]
    rows = []
    for g in grouped:
        ids = set(g.get('event_ids', []))
        matches = [e for e in events if ids.intersection(e.get('ids', [review.event_id(e)]))]
        times = g.get('scan_times', [e['ts'] for e in matches])
        if not times:
            continue
        candidate_view_id = g.get('view_id')
        candidate_round_id = g.get('view_id', '')
        rows.append({'clip_id': store.digest([entry['identity'], times, candidate_view_id])[:20],
                     'start': g['start'], 'end': g['end'], 'actor': g.get('actor'),
                     # Retain the established JSON key. The candidate still needs
                     # Agent confirmation before this view id represents a round.
                     'round_id': candidate_round_id, 'scan_times': times,
                     'scan_event_ids': sorted(ids), 'status': 'pending', 'reason': '',
                     'kills': [], 'boundary_evidence': [], 'duplicate_of': None})
    return rows


def prepare(cfg, actors=None):
    with workspace.writer(cfg.state_dir):
        return _prepare(cfg, actors)


def review_index(cfg):
    path = Path(cfg.state_dir) / 'curation' / 'index.json'
    return read(path) if path.is_file() else {}


def _review_queue(entry):
    items = entry.get('review', [])
    queue = [{'ts': item.get('ts', 0), 'reason': item.get('reason'), 'event_id': review.event_id(item)}
             for item in items]
    pending = {(item.get('view_id'), item['ts']) for item in items
               if item.get('reason') in ('counter_feed_mismatch', 'counter_timing_unconfirmed')}
    evidence = Counter()
    legacy = []
    for event in entry.get('events', []):
        bound = event.get('attribution', {}).get('counter_evidence')
        if bound:
            evidence[(event.get('view_id'), bound['ts'])] += 1
        else:
            legacy.append(event)
    for pulse in entry.get('perspective', {}).get('pulses', []):
        key = pulse['view_id'], pulse['ts']
        if key in pending:
            continue
        count = evidence[key] + sum(event.get('view_id') == key[0] and abs(event['ts'] - key[1]) <= 1.1
                                    for event in legacy)
        if count != pulse['count']:
            queue.append({'ts': pulse['ts'], 'reason': 'counter_feed_mismatch',
                          'counter_increment': pulse['count'], 'recorded_events': count})
    return queue


def _scan_snapshot(entry, revision, info, cfg):
    settings = entry.get('scan_settings')
    if entry and not settings and cfg.profile != 'auto' and not getattr(cfg, 'path', None):
        cfg = autolayout.resolve_source(cfg, revision['path'], media_info=info)
    if getattr(cfg, 'path', None) and store.source_path_id(cfg.path) == store.source_path_id(revision['path']):
        if not store.cache_valid(entry, cfg.path, cfg):
            return {}
        settings = settings or store.scan_payload(cfg)
    if not store.delivery_scan_valid(entry, revision, info['duration'], settings):
        return {}
    keys = ('identity', 'cfg_fingerprint', 'events', 'hits', 'review', 'perspective', 'phase',
            'coverage', 'media_info', 'status')
    return {**{k: entry[k] for k in keys if k in entry}, 'scan_settings': json.loads(json.dumps(settings))}


def scan_current(source, entry):
    if not source.get('scan_valid') or not source.get('snapshot'):
        return False
    snapshot = read(source['snapshot'])
    settings = entry.get('scan_settings') or snapshot.get('scan_settings')
    return (store.delivery_scan_valid(entry, source['identity'], source['media_info']['duration'], settings)
            and source.get('scan_fingerprint') == entry.get('cfg_fingerprint')
            and all(snapshot.get(k) == entry.get(k) for k in ('cfg_fingerprint', 'events', 'hits',
                    'review', 'perspective', 'phase', 'coverage', 'identity')))


def _register_snapshot(source, target, snapshot, entry, info):
    store.atomic_json(target, snapshot)
    queue = _review_queue(entry) if snapshot else [{'ts': 0, 'reason': 'missing_complete_scan'}]
    previous = source.get('review_queue', [])
    for i, item in enumerate(queue):
        prior = next((q for q in previous if all(q.get(k) == v for k, v in item.items())), {})
        item.update(item_id=f'{source["source_id"][:12]}-{i + 1}', status=prior.get('status', 'pending'),
                    resolution=prior.get('resolution', ''), evidence=prior.get('evidence', []))
    duration = info['duration']
    source.setdefault('overview_times', [min(1., duration * .1), duration * .5, max(0., duration - .2)])
    source.pop('error', None)
    source.update(scan_valid=bool(snapshot), scan_fingerprint=snapshot.get('cfg_fingerprint'),
                  snapshot=str(target), snapshot_sha256=store.file_sha256(target), media_info=info,
                  review_queue=queue, review={'status': 'pending', 'reason': '', 'evidence': [], 'unresolved': []})


def _refresh_saved_plan(plan_path, plan, results, cfg):
    """补扫改变的是扫描材料；保留已作决定和证据，同时显式排队新增线索。"""
    changed = []
    for source in plan['sources']:
        entry = results['videos'].get(source['source_id'], {})
        info = media.probe(source['path'])
        snapshot = _scan_snapshot(entry, source['identity'], info, cfg)
        valid = bool(snapshot)
        old = read(source['snapshot']) if source.get('snapshot') and Path(source['snapshot']).is_file() else None
        if source.get('scan_valid') == valid and old == snapshot:
            continue
        source.setdefault('review_history', []).append(copy.deepcopy(source['review']))
        source.setdefault('snapshot_history', []).append({k: source.get(k) for k in ('snapshot', 'snapshot_sha256')})
        target = Path(plan_path).parent / 'sources' / f'{source["source_id"]}-{store.digest(snapshot)[:16]}.json'
        _register_snapshot(source, target, snapshot, entry, info)
        if valid:
            previous_clips = [c for c in plan['clips'] if c['source_id'] == source['source_id']]
            known_times = [t for c in previous_clips for t in c.get('scan_times', [])]
            for candidate in candidates(entry, cfg):
                if any(c['clip_id'] == candidate['clip_id'] for c in previous_clips):
                    continue
                if all(any(abs(t - prior) < .01 for prior in known_times) for t in candidate['scan_times']):
                    continue
                candidate.update(source_id=source['source_id'],
                                 reason='补扫出现新线索；与已有最终决定对照后合并或排除')
                plan['clips'].append(candidate)
        changed.append(source['source_id'])
    if changed:
        store.atomic_json(plan_path, plan)
    return changed


def _prepare(cfg, actors):
    results = store.load_results(cfg)
    paths = [str(Path(cfg.video).resolve())] if cfg.video else core.discover_videos(cfg)
    if not paths:
        raise ValueError('没有选中的视频')
    index = review_index(cfg)
    selected = {store.source_path_id(p): store.identity(p) for p in paths}
    existing = {index[sid]['plan'] for sid in selected if sid in index}
    for path in existing:
        if not Path(path).is_file():
            continue
        prior = read(path)
        if ({s['source_id']: s['identity'] for s in prior['sources']} == selected
                and prior['settings']['actors'] == (actors or [])
                and prior['settings']['min_kills'] == cfg.min_kills):
            changed = _refresh_saved_plan(path, prior, results, cfg)
            return {'plan': str(path), 'task_id': prior['task_id'], 'reused': True,
                    'refreshed_sources': changed,
                    'sources': len(paths), 'candidates': len(prior['clips']),
                    'next_action': '继续已有清单及证据，不覆盖已经作出的内容决定'}
    task_id = uuid.uuid4().hex
    folder = Path(cfg.state_dir) / 'curation' / task_id
    plan = {'version': 1, 'kind': 'so2-curated-delivery', 'task_id': task_id,
            'input': cfg.video or cfg.video_dir, 'input_kind': 'file' if cfg.video else 'directory',
            'output_dir': cfg.output_dir,
            'state_dir': cfg.state_dir, 'date_zone': cfg.date_zone,
            'date': store.now(cfg).strftime('%Y-%m-%d'),
            'settings': {'min_kills': cfg.min_kills, 'actors': actors or [],
                         'grouping': 'round', 'categories': {}},
            'sources': [], 'clips': [], 'evidence_manifests': [], 'output_reviews': {}}
    for path in paths:
        sid = store.source_path_id(path)
        entry = results['videos'].get(sid, {})
        source = {'source_id': sid, 'path': path, 'identity': store.identity(path),
                  'review': {'status': 'pending', 'reason': '', 'evidence': [], 'unresolved': []}}
        try:
            info = media.probe(path)
            snapshot = _scan_snapshot(entry, source['identity'], info, cfg)
            _register_snapshot(source, folder / 'sources' / f'{sid}.json', snapshot, entry, info)
            if snapshot:
                plan['clips'].extend(dict(clip, source_id=sid) for clip in candidates(entry, cfg))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            source.update(scan_valid=False, error=str(error), review_queue=[])
        prior = entry.get('curated_delivery')
        if prior:
            source['previous_delivery'] = prior
        plan['sources'].append(source)
    path = folder / 'plan.json'
    store.atomic_json(path, plan)
    for source in plan['sources']:
        index[source['source_id']] = {'plan': str(path), 'task_id': task_id,
                                     'source_identity': source['identity']}
    store.atomic_json(Path(cfg.state_dir) / 'curation' / 'index.json', index)
    return {'plan': str(path), 'task_id': task_id, 'sources': len(paths), 'candidates': len(plan['clips']),
            'next_action': '当前 Agent 逐源查看证据并补查遗漏，填写最终决定；不要交回用户审核'}
