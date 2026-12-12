import logging
import subprocess

import cv2

import media
import perspective


def _same_row(a, b):
    return (a.get('mode') == b.get('mode') == 'spectator'
            and perspective._same_avatar(a.get('avatar'), b.get('avatar'))
            and perspective._same_portrait(a.get('avatar'), b.get('avatar')))


def needs_check(history, current):
    if len(history) < 3 or current.get('mode') != 'spectator' or not current.get('avatar'):
        return False
    first, before, pending = history[-3:]
    return (pending.get('count') is not None and first.get('count') == before.get('count') == pending['count'] - 1
            and .15 <= current['ts'] - pending['ts'] <= .5 and 0 < pending['ts'] - before['ts'] <= .5
            and 0 < before['ts'] - first['ts'] <= .5
            and _same_row(first, pending) and _same_row(before, pending)
            and not perspective._same_avatar(pending['avatar'], current['avatar']))


def confirm(pending, current, checks):
    if len(checks) != 2 or not pending['ts'] < checks[0]['ts'] < checks[1]['ts'] < current['ts']:
        return None
    row = pending.get('counter_evidence', {}).get('selected_row')
    if not row:
        return None
    evidence = []
    for sample in checks:
        reading = sample.get('counter_evidence', {})
        if (not _same_row(pending, sample) or sample.get('count') != pending['count']
                or reading.get('selected_row') != row
                or reading.get('counter', {}).get('confidence', 0) < .8):
            return None
        evidence.append({'ts': sample['ts'], 'selected_row': reading['selected_row'], 'counter': reading['counter']})
    return dict(checks[-1], counter_evidence=dict(checks[-1]['counter_evidence'], rechecks=evidence))


def recheck(path, cfg, reader, pending, current):
    gap = current['ts'] - pending['ts']
    times = [pending['ts'] + gap * f for f in (.25, .75)]
    rects = media.perspective_rects(cfg)
    try:
        frames = list(media.display_frames(path, times))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logging.warning('观战切人前补帧失败，保留疑点：%s', error)
        return None
    if len(frames) != 2 or not cv2.norm(frames[0][1], frames[1][1], cv2.NORM_INF):
        return None
    checks = []
    for ts, frame in frames:
        context = {name: frame[y:y+h, x:x+w] for name, (x, y, w, h) in rects.items()
                   if name in ('spectator', 'spectator_right')}
        signal = perspective.spectator_signal(context, frame.shape[1], frame.shape[0], rects, reader)
        if not signal or not signal.get('avatar'):
            return None
        checks.append(dict(signal, ts=ts))
    return confirm(pending, current, checks)
