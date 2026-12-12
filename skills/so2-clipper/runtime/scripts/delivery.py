"""Agent 内容决定的执行层：证据、同回合清单、分类发布与逐项恢复。

本模块不冒充视觉模型。prepare 的候选必须由当前 Agent 看图后确认；
deliver 只消费有依据的决定，保留 OCR 原记录，不能将候选生成当作内容验收。
"""
import copy
import math
import os
import re
import shutil
import subprocess
import uuid
from collections import Counter
from pathlib import Path

import clip_files
import config
import evidence
import extraction
import media
import store
import workspace
from delivery_prepare import candidates, prepare, read, review_index, scan_current
from delivery_models import (DeliveryJournal, DeliveryPlan, DeliveryRun,
                             EvidenceManifest, FileRecord, JournalItem, OutputReview,
                             PendingMove, PreparedClip)

WEAPONS = ('狙击枪', '步枪', '冲锋枪', '手枪', '霰弹枪', '投掷物', '近战')


def _cfg(plan):
    return config.load_config(['--output-dir', plan['output_dir'], '--state-dir', plan['state_dir'],
                              '--date-zone', plan['date_zone'], '--identity-mode', 'auto'])


def _within(path, root):
    value, root = Path(path).resolve(), Path(root).resolve()
    if value == root or not value.is_relative_to(root):
        raise ValueError(f'路径超出本次范围：{value}')
    return value


def _safe(text):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(text)).strip(' .')[:70]
    if not value or value.lower().split('.')[0] in ('con', 'prn', 'aux', 'nul',
            *('com' + str(i) for i in range(1, 10)), *('lpt' + str(i) for i in range(1, 10))):
        raise ValueError('文件名或分类名称无效')
    return value


def _record(path) -> FileRecord:
    return {'identity': store.identity(path), 'sha256': store.file_sha256(path)}


def _record_valid(path, record: FileRecord) -> bool:
    try:
        return store.identity(path) == record['identity'] and store.file_sha256(path) == record['sha256']
    except (OSError, KeyError, ValueError):
        return False


def make_evidence(plan_path, source_id=None, clip_id=None, times=None,
                  output_clip=False) -> EvidenceManifest:
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    clip = next((c for c in plan['clips'] if c['clip_id'] == clip_id), None)
    if clip_id and clip is None:
        raise ValueError('片段 ID 不存在')
    sid = clip['source_id'] if clip else source_id
    source = next((s for s in plan['sources'] if s['source_id'] == sid), None)
    if source is None:
        raise ValueError('需要本清单中的 source-id 或 clip-id')
    if output_clip:
        if clip is None:
            raise ValueError('成片证据需要 clip-id')
        saved = read(plan_path.parent / 'delivery.json')['items'][clip_id]
        path = saved['path']
        duration = media.probe(path)['duration']
        points = times or evidence.window_times(0, duration,
                   [k['ts'] - clip['start'] for k in clip.get('kills', [])])
    else:
        path = source['path']
        if store.identity(path) != source['identity']:
            raise ValueError('源录像变化，必须重新复核')
        points = times or (evidence.window_times(clip['start'], clip['end'],
                   [k['ts'] for k in clip['kills']] or clip.get('source_times', clip['scan_times'])) if clip else source['overview_times'])
    result = evidence.bundle(path, points, plan_path.parent / 'evidence')
    with workspace.writer(plan['state_dir'], wait_seconds=5):
        latest = read(plan_path)
        if latest['task_id'] != plan['task_id'] or store.identity(path) != result['source_identity']:
            raise ValueError('抽帧期间清单或文件发生变化')
        if output_clip:
            current = read(plan_path.parent / 'delivery.json')['items'].get(clip_id, {})
            if current.get('identity') != result['source_identity'] or saved.get('sha256') != current.get('sha256'):
                raise ValueError('成片已被修订，需重新取证')
            latest['output_reviews'][clip_id] = {'status': 'pending', 'reason': '',
                  'identity': result['source_identity'], 'sha256': saved['sha256'],
                  'evidence_manifest': result['manifest']}
        elif result['manifest'] not in latest['evidence_manifests']:
            if not any(s['source_id'] == sid and s['identity'] == result['source_identity'] for s in latest['sources']):
                raise ValueError('源修订已不在当前清单')
            latest['evidence_manifests'].append(result['manifest'])
        store.atomic_json(plan_path, latest)
    return result


def _source_frames(plan, source):
    frames = {}
    for path in plan.get('evidence_manifests', []):
        data = read(path)
        if data.get('source_identity') == source['identity']:
            _, items = evidence.read_bundle(path, source['identity'])
            frames.update(items)
    return frames


def _times(refs, frames):
    if not refs:
        raise ValueError('内容决定缺少实际画面依据')
    try:
        return [frames[str(Path(p).resolve())]['ts'] for p in refs]
    except KeyError as error:
        raise ValueError('画面未登记在本源证据清单') from error


def validate_plan(plan: DeliveryPlan) -> tuple[object, list[PreparedClip], list[dict], list[dict]]:
    if plan.get('version') != 1 or plan.get('kind') != 'so2-curated-delivery':
        raise ValueError('不支持的交付清单格式')
    cfg = _cfg(plan)
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', plan['date']):
        raise ValueError('交付日期格式无效')
    sources = {s['source_id']: s for s in plan['sources']}
    if len(sources) != len(plan['sources']) or not sources:
        raise ValueError('源清单为空或重复')
    clips = {c['clip_id']: c for c in plan['clips']}
    if len(clips) != len(plan['clips']):
        raise ValueError('clip_id 重复')
    prepared, unresolved, failed, frames_by_source = [], [], [], {}
    scans = store.load_results(cfg)['videos']
    for sid, source in sources.items():
        input_path, source_path = Path(plan['input']).resolve(), Path(source['path']).resolve()
        if (source_path != input_path if plan['input_kind'] == 'file' else not source_path.is_relative_to(input_path)):
            raise ValueError('源录像超出本批输入范围')
        if sid != store.source_path_id(source['path']):
            raise ValueError('源 ID 与路径不一致')
        try:
            if source['identity'] != store.identity(source['path']):
                raise ValueError('源录像已变化')
            if source.get('snapshot'):
                if store.file_sha256(source['snapshot']) != source['snapshot_sha256']:
                    raise ValueError('原扫描快照已变化')
            frames_by_source[sid] = _source_frames(plan, source)
        except (OSError, ValueError) as error:
            failed.append({'source_id': sid, 'reason': str(error)})
        decision = source.get('review', {})
        if decision.get('status') != 'reviewed' or not decision.get('reason'):
            unresolved.append({'source_id': sid, 'reason': '源级完整范围及漏检检查尚未结束'})
        elif sid not in {f['source_id'] for f in failed}:
            _times(decision.get('evidence'), frames_by_source[sid])
        for item in source.get('review_queue', []):
            if item.get('status') != 'resolved' or not item.get('resolution'):
                unresolved.append({'source_id': sid, 'item_id': item.get('item_id'),
                                   'reason': item.get('reason', '扫描疑点未处理')})
            elif sid not in {f['source_id'] for f in failed}:
                _times(item.get('evidence'), frames_by_source[sid])
        unresolved.extend({'source_id': sid, 'reason': reason} for reason in decision.get('unresolved', []))
        if sid in frames_by_source and not scan_current(source, scans.get(sid, {})):
            unresolved.append({'source_id': sid, 'reason': '缺少有效全长扫描，不能证明本源完整覆盖'})
    failed_ids = {f['source_id'] for f in failed}
    seen_kills = set()
    for clip in plan['clips']:
        sid, state = clip['source_id'], clip['status']
        if sid not in sources or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', clip['clip_id']):
            raise ValueError('片段身份无效')
        if state not in ('pending', 'unresolved', 'keep', 'reject', 'duplicate'):
            raise ValueError('片段状态无效')
        if state in ('pending', 'unresolved'):
            unresolved.append({'clip_id': clip['clip_id'], 'reason': clip.get('reason') or '片段待复核'})
            continue
        if not clip.get('reason'):
            raise ValueError('最终决定需要具体原因')
        if state == 'duplicate':
            retained = clips.get(clip.get('duplicate_of'))
            if not retained or retained['status'] != 'keep' or retained['clip_id'] == clip['clip_id']:
                raise ValueError('重复条目必须指向本清单保留片段')
            if sid not in failed_ids:
                _times(clip.get('boundary_evidence'), frames_by_source[sid])
            continue
        if state == 'reject' or sid in failed_ids:
            continue
        source = sources[sid]
        frames = frames_by_source[sid]
        start, end = clip['start'], clip['end']
        duration = source['media_info']['duration']
        if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration:
            raise ValueError('交付区间超出源录像')
        kills = clip.get('kills', [])
        if len(kills) < plan['settings']['min_kills'] or not clip.get('round_id') or not clip.get('actor'):
            raise ValueError('保留片段缺少同回合人物或未达到最低杀数')
        actors = plan['settings'].get('actors', [])
        if actors and clip['actor'].strip().casefold() not in {a.strip().casefold() for a in actors}:
            raise ValueError('保留片段人物不在本批目标集合')
        weapons = set()
        for kill in kills:
            ts = kill['ts']
            if not isinstance(ts, (float, int)) or not math.isfinite(ts) or not start <= ts < end:
                raise ValueError('击杀不在最终范围内')
            if str(kill.get('actor', '')).strip().casefold() != clip['actor'].strip().casefold() or kill.get('weapon') not in WEAPONS:
                raise ValueError('逐杀人物或武器类别未确认')
            weapons.add(kill['weapon'])
            points = _times(kill.get('evidence'), frames)
            if not any(ts - 2 <= t <= ts for t in points) or not any(ts < t <= ts + 2 for t in points):
                raise ValueError('逐杀依据需要动作前及结果后的源画面')
            token = (sid, clip['actor'], round(ts, 3))
            if token in seen_kills:
                raise ValueError('同源同人物同一击杀重复交付')
            seen_kills.add(token)
        points = _times(clip.get('boundary_evidence'), frames)
        if not any(abs(t - start) <= 1 for t in points) or not any(abs(t - end) <= 1 for t in points):
            raise ValueError('缺少最终首尾的源画面依据')
        category = next(iter(weapons)) if len(weapons) == 1 else '混合'
        category_name = _safe(plan['settings'].get('categories', {}).get(category, category))
        content_key = store.digest({'source': source['identity'], 'start': start, 'end': end,
                                   'kills': [{k: v for k, v in item.items() if k != 'evidence'} for item in kills],
                                   'encoder': 'libx264-fast-crf18-aac128-vfr'})
        name = f'{category_name}_{len(kills)}杀_{_safe(Path(source["path"]).stem)}_{start:.3f}-{end:.3f}_{content_key[:16]}.mp4'
        target = _within(Path(plan['output_dir']) / plan['date'] / category_name / name, plan['output_dir'])
        prepared.append({'clip': clip, 'source': source, 'key': content_key, 'category': category,
                         'target': str(target)})
    if len({p['target'] for p in prepared}) != len(prepared):
        raise ValueError('交付路径冲突')
    return cfg, prepared, unresolved, failed


def _move_owned(path, target, record, root):
    path = _within(path, root)
    if not _record_valid(path, record):
        raise ValueError('待移动文件身份变化，未覆盖')
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError('移动目标已存在，未覆盖')
    try:
        os.rename(path, target)
    except OSError as error:
        if error.errno != 18 and getattr(error, 'winerror', None) != 17:
            raise
        transfer = target.with_name(target.name + '.' + uuid.uuid4().hex + '.part')
        shutil.copy2(path, transfer)
        if store.file_sha256(transfer) != record['sha256']:
            raise ValueError('跨卷复制哈希不符')
        os.rename(transfer, target)
        path.unlink()
    return _record(target)


def _finish_move(move: PendingMove, root):
    """恢复 rename 成功但日志尚未提交的窗口，也覆盖跨卷复制后源被占用。"""
    source, target = _within(move['from'], root), Path(move['to']).resolve()
    if target.is_file():
        record = _record(target)
        if record['sha256'] != move['record']['sha256']:
            raise ValueError('未完成移动的目标内容冲突')
        if source.exists():
            if not _record_valid(source, move['record']):
                raise ValueError('移动源发生变化，未移除')
            source.unlink()
        return record
    return _move_owned(source, target, move['record'], root)


def _output_review(plan, clip_id, item):
    decision = plan.get('output_reviews', {}).get(clip_id, {})
    if decision.get('status') != 'confirmed' or not decision.get('reason'):
        return False
    if decision.get('identity') != item['identity'] or decision.get('sha256') != item['sha256']:
        return False
    _, frames = evidence.read_bundle(decision['evidence_manifest'], item['identity'])
    points = [v['ts'] for v in frames.values()]
    duration = item['end'] - item['start']
    return min(points) <= .5 and max(points) >= duration - .5


def deliver(plan_path):
    plan = read(plan_path)
    with workspace.writer(plan['state_dir']):
        return _deliver(plan_path)


def _prepare_frozen_execution(plan_path) -> DeliveryRun:
    """Validate and freeze the content decisions before execution begins."""
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    cfg, prepared, unresolved, failures = validate_plan(plan)
    _within(plan_path, Path(cfg.state_dir) / 'curation')
    folder = plan_path.parent
    journal_path = folder / 'delivery.json'
    journal = read(journal_path) if journal_path.is_file() else {'version': 1, 'items': {}, 'retired': []}
    if set(journal['items']) - {clip['clip_id'] for clip in plan['clips']}:
        raise ValueError('已有交付条目不能从清单静默删除，请明确 reject 或 duplicate 决定')

    run_id = uuid.uuid4().hex
    run_folder = workspace.run_dir(cfg, run_id)
    frozen = run_folder / 'delivery-plan.json'
    store.atomic_json(frozen, plan)
    store.atomic_json(run_folder / 'scan-index-before.json', store.load_results(cfg))
    journal.update(run_id=run_id, status='delivering', plan=str(plan_path), snapshot=str(frozen))
    store.atomic_json(journal_path, journal)
    return DeliveryRun(
        plan_path=plan_path, plan=plan, cfg=cfg, prepared=prepared,
        unresolved=unresolved, failures=failures, folder=folder,
        journal_path=journal_path, journal=journal, run_id=run_id,
        run_folder=run_folder, frozen=frozen,
        output_reviews=copy.deepcopy(plan.get('output_reviews', {})),
        current_ids={row['clip']['clip_id'] for row in prepared},
    )


def _retire_file(run, item):
    backup = Path(item.get('backup') or Path(run.cfg.state_dir) / 'backups' / 'delivery' /
                  run.run_id / Path(item['path']).name)
    _within(backup, Path(run.cfg.state_dir) / 'backups')
    item['backup'] = str(backup)
    store.atomic_json(run.journal_path, run.journal)
    _finish_move({'from': item['path'], 'to': str(backup), 'record': item}, run.plan['output_dir'])
    run.journal['retired'].append({k: v for k, v in item.items() if k != 'previous'})


def _recover_attempt(run, cid):
    items = run.journal['items']
    item = items.get(cid)
    while item and item.get('status') == 'encoding':
        target = _within(item['path'], run.plan['output_dir'])
        if target.exists() or item.get('backup'):
            if not item.get('backup'):
                saved = clip_files.verified_publication(run.cfg, item['key'], target)
                item.update(identity=store.identity(target), sha256=saved['sha256'])
            _retire_file(run, item)
        item = item.get('previous')
        if item:
            items[cid] = item
        else:
            items.pop(cid, None)
        store.atomic_json(run.journal_path, run.journal)
    if item and set(item) == {'error'}:
        items.pop(cid)
        item = None
    return item


def _execute_clip(run: DeliveryRun, row: PreparedClip) -> None:
    """Execute one keep decision; journal each recoverable step before moving on."""
    plan, cfg = run.plan, run.cfg
    journal, journal_path = run.journal, run.journal_path
    output_reviews = run.output_reviews
    clip, source, target = row['clip'], row['source'], Path(row['target'])
    cid = clip['clip_id']
    try:
        prior: JournalItem | None = _recover_attempt(run, cid)
        if prior and prior.get('pending_move'):
            move = prior['pending_move']
            _within(move['to'], plan['output_dir'])
            record = _finish_move(move, plan['output_dir'])
            prior.update(path=move['to'], **record)
            prior.pop('pending_move')
            store.atomic_json(journal_path, journal)
        if prior and prior.get('key') == row['key'] and prior.get('path') and _record_valid(prior['path'], prior):
            if Path(prior['path']).resolve() != target:
                if target.exists():
                    raise ValueError('分类目标已存在且没有本次移动记录')
                prior['pending_move'] = {'from': prior['path'], 'to': str(target),
                                         'record': {'identity': prior['identity'], 'sha256': prior['sha256']}}
                store.atomic_json(journal_path, journal)
                record = _finish_move(prior['pending_move'], plan['output_dir'])
                prior.update(path=str(target), **record)
                prior.pop('pending_move')
                output_reviews.pop(cid, None)
            item = dict(prior, status='reused', category=row['category'])
            item.pop('error', None)
        else:
            if target.exists():
                raise ValueError('目标已存在且与当前交付记录不符，原文件保留')
            journal['items'][cid] = {'key': row['key'], 'path': str(target), 'status': 'encoding',
                                     'previous': prior}
            store.atomic_json(journal_path, journal)
            result = extraction.extract_segment(source['path'], clip['start'], clip['end'], target, cfg,
                                                len(clip['kills']), row['key'])
            if result.status == 'failed':
                raise ValueError(result.error)
            extraction.validate_clip(target, clip['end'] - clip['start'], source['media_info'], full_decode=True)
            item = {'key': row['key'], 'path': str(target), 'status': 'generated', **_record(target),
                    'category': row['category'], 'full_decode': True,
                    'source_id': source['source_id'], 'start': clip['start'], 'end': clip['end'],
                    'kill_count': len(clip['kills']), 'actor': clip['actor']}
            output_reviews.pop(cid, None)
            if prior and prior.get('path') != str(target):
                item['superseded'] = prior
        journal['items'][cid] = item
        store.atomic_json(journal_path, journal)

        previous = item.get('superseded')
        if previous:
            _retire_file(run, previous)
            item.pop('superseded', None)
            store.atomic_json(journal_path, journal)

        # 成片落盘后再制图；证据生成中断时可复用片段，不重复编码。
        decision = output_reviews.get(cid)
        if not decision or decision.get('identity') != item['identity']:
            duration = media.probe(item['path'])['duration']
            pack: EvidenceManifest = evidence.bundle(item['path'], evidence.window_times(
                0, duration, [kill['ts'] - clip['start'] for kill in clip['kills']]),
                run.folder / 'output-evidence')
            output_reviews[cid] = {'status': 'pending', 'reason': '', 'identity': item['identity'],
                                  'sha256': item['sha256'], 'evidence_manifest': pack['manifest'],
                                  'cards': pack['cards']}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        run.failures.append({'clip_id': cid, 'reason': str(error)})
        if cid in journal['items']:
            journal['items'][cid]['error'] = str(error)
    store.atomic_json(journal_path, journal)
    plan['output_reviews'] = output_reviews
    store.atomic_json(run.plan_path, plan)


def _retire_rejected_or_duplicate(run: DeliveryRun) -> None:
    """Back up excluded old outputs only after any retained duplicate is usable."""
    plan, journal = run.plan, run.journal
    for clip in plan['clips']:
        cid = clip['clip_id']
        if clip['status'] not in ('reject', 'duplicate') or cid not in journal['items']:
            continue
        if clip['status'] == 'duplicate':
            retained = journal['items'].get(clip['duplicate_of'], {})
            if clip['duplicate_of'] not in run.current_ids or not _record_valid(retained.get('path', ''), retained):
                run.failures.append({'clip_id': cid, 'reason': '保留版本尚未就位，旧片保留'})
                continue
        try:
            prior = _recover_attempt(run, cid)
            if not prior:
                continue
            if prior.get('superseded'):
                _retire_file(run, prior['superseded'])
                prior.pop('superseded')
            _retire_file(run, prior)
            del journal['items'][cid]
        except (OSError, ValueError) as error:
            run.failures.append({'clip_id': cid, 'reason': str(error)})


def _collect_outputs(run: DeliveryRun) -> list[dict]:
    """Collect only recorded outputs that still pass identity and content review."""
    outputs = []
    failed_clips = {failure.get('clip_id') for failure in run.failures}
    for row in run.prepared:
        cid = row['clip']['clip_id']
        item = run.journal['items'].get(cid, {})
        if cid in failed_clips or not _record_valid(item.get('path', ''), item):
            continue
        try:
            confirmed = _output_review(run.plan, cid, item)
        except (OSError, ValueError) as error:
            confirmed = False
            run.unresolved.append({'clip_id': cid, 'reason': str(error)})
        if not confirmed:
            run.unresolved.append({'clip_id': cid, 'reason': '成片画面尚未由 Agent 核对'})
        outputs.append(dict(item, clip_id=cid, content_review='confirmed',
                            output_review='confirmed' if confirmed else 'pending'))
    return outputs


def _commit_index_and_receipt(run: DeliveryRun, outputs: list[dict]) -> dict:
    """Commit the validated index, verify its readback, then record this run's receipt."""
    plan, cfg = run.plan, run.cfg
    journal, journal_path = run.journal, run.journal_path
    # 索引只消费本清单实际校验通过的成片；原 OCR 事件和历史回执保留。
    results = store.load_results(cfg)
    retired_paths = {r['path'] for r in journal['retired']} - {o['path'] for o in outputs}
    for source in plan['sources']:
        sid = source['source_id']
        entry = results['videos'].setdefault(sid, {'path': source['path'], 'identity': source['identity']})
        active = [output for output in outputs if output['source_id'] == sid]
        managed = {output['key'] for output in active}
        entry['clips'] = [clip for clip in entry.get('clips', [])
                          if clip.get('path') not in retired_paths and clip.get('key') not in managed]
        entry['clips'].extend(active)
        entry['curated_delivery'] = {'plan': str(run.plan_path), 'task_id': plan['task_id'],
             'source_identity': source['identity'], 'journal': str(journal_path), 'run_id': run.run_id}
    store.save_results(cfg, results)
    loaded = store.load_results(cfg)
    for item in outputs:
        current = loaded['videos'][item['source_id']]['clips']
        owned = [clip for clip in current if clip.get('clip_id') == item['clip_id']]
        if (len(owned) != 1 or owned[0].get('path') != item['path'] or owned[0].get('key') != item['key']
                or not _record_valid(item['path'], item) or any(c.get('path') in retired_paths for c in current)):
            run.failures.append({'clip_id': item['clip_id'], 'reason': '当前文件、交付清单和索引读回不一致'})

    failures, unresolved = run.failures, run.unresolved
    code = 1 if failures else 3 if unresolved else 0
    receipt = {'version': 1, 'run_id': run.run_id, 'task_id': plan['task_id'], 'exit_code': code,
               'status': 'complete' if code == 0 else 'partial', 'plan': str(run.plan_path),
               'snapshot': str(run.frozen), 'outputs': outputs, 'unresolved': unresolved,
               'failures': failures, 'categories': dict(Counter(output['category'] for output in outputs)),
               'playback': 'not_performed', 'listening': 'not_performed',
               'user_acceptance': 'not_recorded'}
    receipt_path = run.run_folder / 'receipt.json'
    store.atomic_json(receipt_path, receipt)
    journal.update(status=receipt['status'], receipt=str(receipt_path), exit_code=code,
                   unresolved=unresolved, failures=failures)
    store.atomic_json(journal_path, journal)
    return {**receipt, 'receipt': str(receipt_path),
            'next_action': '检查 output_reviews 的成片画面并回填后再次 deliver；自行修复可解决的疑点，不等待用户继续'
                           if code else '本批交付完成，按回执汇报'}


def _deliver(plan_path) -> dict:
    """Run the fixed phases while the caller holds the state writer lock."""
    run = _prepare_frozen_execution(plan_path)
    for row in run.prepared:
        _execute_clip(run, row)
    _retire_rejected_or_duplicate(run)
    outputs = _collect_outputs(run)
    return _commit_index_and_receipt(run, outputs)


def status(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    journal = plan_path.parent / 'delivery.json'
    return {'plan': str(plan_path), 'task_id': plan['task_id'],
            'source_reviews': dict(Counter(s['review']['status'] for s in plan['sources'])),
            'clip_decisions': dict(Counter(c['status'] for c in plan['clips'])),
            'delivery': read(journal) if journal.is_file() else None,
            'next_action': '按当前清单继续证据复核／deliver，不按旧 OCR 分组重新导出'}
