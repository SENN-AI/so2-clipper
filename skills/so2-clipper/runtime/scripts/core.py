"""击杀判定与共享扫描流程。解码、结果存储和片段提取各有独立职责。"""
import logging
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import config
import media
import store
import warmup
import perspective
import spectator_recheck
import visual_feed
import autolayout
from feed_tracking import (NAME_SIM, NAME_SIM_LONG, NAME_SIM_SHORT_MAXLEN, SIG_NEAR_DUP,
                           _accept_any, _accept_hit, _classify_boxes, _is_kill_side, _merge_visual,
                           _name_like, _norm_text, _row_signature, _same_event, _same_row, _similar,
                           filter_same_player_events, merge_events, merge_review, observe_hits)
from store import cfg_fingerprint, load_results, save_results
# 仅保留已有 Python 入口兼容。当前编排直接依赖 extraction / autolayout。
from extraction import extract_clips, _clip_ok, extract_segment as _ffmpeg_extract, merge_overlapping

log = logging.getLogger('so2clipper')
DIFF_THRESHOLD = 25
_READERS = {}


@dataclass
class ScanResult:
    path: str
    status: str
    hits: list = field(default_factory=list)
    events: list = field(default_factory=list)
    review: list = field(default_factory=list)
    error: str | None = None
    stats: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)
    coverage: list = field(default_factory=list)
    origin: str = 'ocr'
    phase: dict = field(default_factory=dict)
    perspective: dict = field(default_factory=dict)


def build_reader(cfg):
    key = (tuple(cfg.languages), cfg.gpu)
    if key not in _READERS:
        import easyocr
        import sys
        torch = sys.modules.get('torch')
        if not cfg.gpu and torch is not None:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        _READERS[key] = easyocr.Reader(cfg.languages, gpu=cfg.gpu,
                                      download_enabled=os.environ.get('SO2_CLIPS_OFFLINE') != '1',
                                      model_storage_directory=os.environ.get('SO2_CLIPS_MODEL_DIR'))
    return _READERS[key]


def read_roi(reader, roi_bgr, cfg):
    return reader.readtext(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB), paragraph=False,
                           decoder='greedy', allowlist=cfg.allowlist)


compute_region = media.compute_region
def prepare_cfg(cfg, path):
    """旧 Python 入口；来源解析的维护位置是 autolayout.resolve_source。"""
    return autolayout.resolve_source(cfg, path)


def _probe_duration(path):
    return media.probe(path)['duration']


def _probe_video(path):
    info = media.probe(path)
    return info['width'], info['height']


def _probe_fps(path):
    return media.probe(path)['fps']


def _use_ffmpeg_engine(cfg, video_path):
    engine = getattr(cfg, 'effective_engine', cfg.scan_engine)
    return engine == 'ffmpeg' or (engine == 'auto' and _probe_fps(video_path) >= 90)


def discover_videos(cfg):
    root = Path(cfg.video_dir).resolve()
    out = Path(cfg.output_dir).resolve()
    state = Path(cfg.state_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'素材目录不存在：{root}')
    videos = []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('.trash', '__pycache__', 'output')
                   and not any((Path(parent) / d).resolve().is_relative_to(p) for p in (out, state))]
        for name in files:
            path = Path(parent) / name
            if path.suffix.lower() in {'.mp4', '.mkv', '.mov', '.ts', '.m2ts', '.flv', '.webm'}:
                if not any(path.resolve().is_relative_to(p) for p in (out, state)):
                    videos.append(str(path.resolve()))
    return sorted(set(videos))


def needs_scan(cfg, results, videos, force=False):
    todo = []
    for path in videos:
        try:
            resolved = autolayout.resolve_source(cfg, path)
            valid = store.cache_valid(results.get('videos', {}).get(store.source_path_id(path)), path, resolved)
        except (OSError, ValueError):
            valid = False
        if force or not valid:
            todo.append(path)
    return todo


def frame_timestamp(cap, frame_idx, fps):
    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    return msec / 1000 if msec and msec > 0 else frame_idx / fps


def _match_hits(roi, reader, cfg, x1, max_x_center):
    return _classify_boxes(read_roi(reader, roi, cfg), cfg, x1, max_x_center)[0]


def _match_hit(roi, reader, cfg, x1, max_x_center):
    hits = _match_hits(roi, reader, cfg, x1, max_x_center)
    return hits[0][:4] if hits else None


def _scan_shared(path, cfg, seg_id, start, end, engine):
    auto_identity = getattr(cfg, 'identity_mode', 'keywords') == 'auto'
    source_identity = store.identity(path)
    state = (None if cfg.rescan else store.load_progress(cfg, path, start, end)) or {
        'resume_ts': start, 'events': [], 'review': [], 'complete': False,
        'phase_samples': [],
        'stats': {'ocr_calls': 0, 'diff_skips': 0, 'sampled_frames': 0, 'phase_ocr_calls': 0}}
    if state['complete']:
        return state
    resume = max(start, state['resume_ts'] - cfg.sig_window)
    events, review, stats = state['events'], state['review'], state['stats']
    reader = build_reader(cfg)
    phase_reader = reader
    if cfg.filter_warmup and 'ch_sim' not in cfg.languages:
        phase_reader = build_reader(SimpleNamespace(languages=['ch_sim', 'en'], gpu=cfg.gpu))
    phase_samples = state.setdefault('phase_samples', [])
    vision_samples = state.setdefault('vision_samples', [])
    observed_until = vision_samples[-1]['ts'] if auto_identity and vision_samples else -math.inf
    if auto_identity and vision_samples:
        resume = state.get('comparison_ts', resume)
    avatar_boxes = state.setdefault('avatar_boxes', list(getattr(cfg, 'layout_evidence', {}).get('avatar_boxes', [])))
    stats.setdefault('phase_ocr_calls', 0)
    frames = media.ffmpeg_frames if engine == 'ffmpeg' else media.cv2_frames
    x1, _, _, _, max_x = media.crop_rect(cfg)
    prev_gray, last_ocr, last_save = None, -math.inf, time.monotonic()
    last_visible = []
    last_phase = phase_samples[-1]['ts'] if auto_identity and phase_samples else -math.inf
    print(f'  [段 {seg_id + 1}] {Path(path).name} {resume:.1f}～{end:.1f}s / {engine}', flush=True)
    frame_options = {'with_phase': cfg.filter_warmup or auto_identity}
    if auto_identity:
        frame_options['with_identity'] = True
    for sample in frames(path, cfg, resume, end, **frame_options):
        ts, roi = sample[:2]
        if ts <= observed_until + 1e-6:
            if abs(ts - state.get('comparison_ts', -math.inf)) < 1e-6:
                prev_gray, last_ocr = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), ts
            continue
        before_events, before_review = len(events), len(review)
        stats['sampled_frames'] += 1
        if auto_identity:
            current = dict(perspective.signals(sample[3], cfg, avatar_boxes, reader=reader), ts=float(ts))
            if engine == 'ffmpeg' and spectator_recheck.needs_check(vision_samples, current):
                stats['switch_rechecks'] = stats.get('switch_rechecks', 0) + 1
                confirmed = spectator_recheck.recheck(path, cfg, reader, vision_samples[-1], current)
                if confirmed:
                    vision_samples.append(confirmed)
            vision_samples.append(current)
            rows = visual_feed.analyze(roi)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        changed = True
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            changed = cv2.countNonZero(cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)[1]) >= gray.size * cfg.min_change_ratio
        # 与上一次已识别画面比较，保留缓慢累积变化。变化时不等抑制期。
        if auto_identity or changed or ts - last_ocr >= cfg.suppress_after_hit:
            if changed or ts - last_ocr >= cfg.suppress_after_hit:
                prev_gray, last_ocr = gray, ts
                if auto_identity:
                    state['comparison_ts'] = float(ts)
                if auto_identity and (not rows or vision_samples[-1].get('mode') == 'spectator'):
                    stats['visual_skips'] = stats.get('visual_skips', 0) + 1
                    boxes = []
                else:
                    stats['ocr_calls'] += 1
                    boxes = read_roi(reader, roi, cfg)
            else:
                stats['diff_skips'] += 1
                boxes = []
            hits, candidates = (perspective.classify_rows(boxes, x1, max_x, rows) if auto_identity
                                else _classify_boxes(boxes, cfg, x1, max_x))
            previous_visible = last_visible
            last_visible = observe_hits(events, review, hits, ts, cfg)
            if not changed and not auto_identity:
                for old in previous_visible:
                    if not any(old is event for event in last_visible):
                        old.update(last_seen=float(ts), active=True, misses=0)
                        last_visible.append(old)
            for candidate in candidates:
                if candidate['reason'] not in ('missing_victim', 'low_confidence', 'possible_name'):
                    continue
                old = next((e for e in reversed(events) if e.get('row_y') is not None
                            and abs(e['row_y'] - candidate['row_y']) < 12
                            and 0 <= ts - e.get('last_seen', e['ts']) <= 1
                            and _similar(e['signature'].split('|')[0], candidate['signature'].split('|')[0])), None)
                if old:
                    old.update(last_seen=float(ts), active=True, misses=0)
                    last_visible.append(old)
            review.extend(dict(c, ts=float(ts)) for c in candidates)
            if review:
                review[:] = merge_review(review, events, cfg)
        else:
            stats['diff_skips'] += 1
            for event in last_visible:
                event['last_seen'] = float(ts)
        if (cfg.filter_warmup or auto_identity) and (ts - last_phase >= config.WARMUP_INTERVAL - .001
                                  or len(events) > before_events or len(review) > before_review):
            phase_samples.append(dict(warmup.read_phase(phase_reader, sample[2], cfg), ts=float(ts)))
            if auto_identity and 'clock' in phase_samples[-1]:
                vision_samples[-1]['clock'] = phase_samples[-1]['clock']
            stats['phase_ocr_calls'] += 1
            last_phase = ts
        state['resume_ts'] = float(ts)
        if time.monotonic() - last_save >= 60:
            if store.identity(path) != source_identity:
                raise ValueError('扫描期间源文件发生变化，断点未覆盖')
            store.save_progress(cfg, path, start, end, state)
            print(f'  [进度] {Path(path).name} {ts:.1f}/{end:.1f}s，{len(events)} 条候选击杀', flush=True)
            last_save = time.monotonic()
    state['complete'] = True
    state['resume_ts'] = end
    if store.identity(path) != source_identity:
        raise ValueError('扫描期间源文件发生变化，完成段未登记')
    store.save_progress(cfg, path, start, end, state)
    return state


def _scan_segment(path, cfg, seg_id, start, end):
    return _scan_shared(path, cfg, seg_id, start, end, 'cv2')


def _scan_segment_ffmpeg(path, cfg, seg_id, start, end):
    return _scan_shared(path, cfg, seg_id, start, end, 'ffmpeg')


def scan_video(video_path, cfg, start=0.0, end=None):
    path = str(Path(video_path).resolve())
    t0 = time.monotonic()
    try:
        before = store.identity(path)
        cfg = autolayout.resolve_source(cfg, path)
        duration = cfg.media_info['duration']
        end = min(duration, end) if end is not None else duration
        if not (0 <= start < end):
            raise ValueError('扫描区间需要满足 0 <= start < end <= 视频时长')
        print(f'[开始] {Path(path).name} / {cfg.profile} / {cfg.effective_engine}', flush=True)
        count = min(4, cfg.scan_segments)
        fn = _scan_segment_ffmpeg if cfg.effective_engine == 'ffmpeg' else _scan_segment
        if count == 1:
            states = [fn(path, cfg, 0, start, end)]
        else:
            span = (end - start) / count
            ranges = [(start + i * span, min(end, start + (i + 1) * span + cfg.sig_window))
                      for i in range(count)]
            with ProcessPoolExecutor(max_workers=count) as pool:
                tasks = [pool.submit(fn, path, cfg, i, s, e) for i, (s, e) in enumerate(ranges)]
                states = [task.result() for task in as_completed(tasks)]
        if store.identity(path) != before:
            raise ValueError('扫描期间源文件发生变化，结果未登记为成功')
        events = merge_events([e for s in states for e in s['events']], cfg.cluster_window)
        auto_identity = getattr(cfg, 'identity_mode', 'keywords') == 'auto'
        if auto_identity:
            samples = [sample for s in states for sample in s.get('vision_samples', [])]
            events, same_player_review, identity_state = perspective.attribute(
                events, [], samples, start, end)
        else:
            identity_state = {}
            events, same_player_review = filter_same_player_events(events, cfg)
        review = merge_review([r for s in states for r in s['review']] + same_player_review, events, cfg)
        if auto_identity:
            events, review = perspective.check_first_visible(events, review, cfg.sig_window)
        phase = {'checked': cfg.filter_warmup, 'intervals': [], 'excluded_events': [], 'excluded_review': []}
        if cfg.filter_warmup:
            samples = [sample for s in states for sample in s.get('phase_samples', [])]
            phase['intervals'] = warmup.intervals(samples, start, end)
            events, review, phase['excluded_events'], phase['excluded_review'] = warmup.filter_events(
                events, review, phase['intervals'])
            review = merge_review(review, events, cfg)
        stats = {key: sum(s['stats'].get(key, 0) for s in states)
                 for key in ('ocr_calls', 'visual_skips', 'diff_skips', 'sampled_frames', 'phase_ocr_calls', 'switch_rechecks')}
        stats['elapsed_seconds'] = time.monotonic() - t0
        if auto_identity and not identity_state.get('views'):
            return ScanResult(path, 'needs_review', review=review + [{'ts': float(start),
                              'reason': 'unknown_view_identity', 'detail': '未确认可跟踪的当前视角 HUD'}],
                              identity=before, coverage=[float(start), float(end)], stats=stats,
                              phase=phase, perspective=identity_state)
        return ScanResult(path, 'complete', [e['ts'] for e in events], events, review,
                          stats=stats, identity=before, coverage=[float(start), float(end)], phase=phase,
                          perspective=identity_state)
    except media.UnknownProfile as error:
        return ScanResult(path, 'needs_review', error=str(error),
                          review=[{'ts': 0.0, 'reason': 'unknown_profile', 'detail': str(error)}])
    except Exception as error:
        log.exception('扫描失败：%s', path)
        return ScanResult(path, 'failed', error=f'{type(error).__name__}: {error}',
                          stats={'elapsed_seconds': time.monotonic() - t0})


def cluster_hits(raw_hits, window):
    # 旧的二元组 API 保留最高置信度代表点；带签名时以首次出现时间为准。
    if not raw_hits:
        return []
    if all(len(h) > 2 for h in raw_hits):
        events = merge_events([{'ts': h[0], 'confidence': h[1], 'signature': h[2]}
                               for h in raw_hits], window)
        return [(e['ts'], e['confidence']) for e in events]
    clusters = []
    for hit in sorted(raw_hits):
        if clusters and hit[0] - clusters[-1][-1][0] <= window:
            clusters[-1].append(hit)
        else:
            clusters.append([hit])
    return [max(group, key=lambda h: h[1])[:2] for group in clusters]


def setup_logging(cfg):
    Path(cfg.log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(cfg.log_file, encoding='utf-8')], force=True)
