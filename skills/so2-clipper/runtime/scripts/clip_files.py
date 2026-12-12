import json
import shutil
import uuid
from pathlib import Path

import store


def _record_path(cfg, key):
    return Path(cfg.tmp_dir) / 'clip-publication' / f'{store.digest(key)}.json'


def record(cfg, key, path, count, sha256):
    if key:
        store.atomic_json(_record_path(cfg, key), dict(key=key, path=str(Path(path).resolve()),
                                                      kill_count=count, sha256=sha256))


def publication(cfg, key):
    file = _record_path(cfg, key)
    if not file.is_file():
        return None
    data = json.loads(file.read_text(encoding='utf8'))
    path = Path(data['path']).resolve()
    if data.get('rename_to') and not path.exists():
        path = Path(data['rename_to']).resolve()
        data.update(path=str(path), kill_count=data['rename_count'])
    if data['key'] != key or not path.is_relative_to(Path(cfg.output_dir).resolve()):
        raise ValueError('成片发布记录与当前任务不符')
    return data


def verified_publication(cfg, key, path):
    saved = publication(cfg, key)
    if not saved or Path(saved['path']) != path.resolve() or store.file_sha256(path) != saved['sha256']:
        raise ValueError('未确认文件归属，已保留原文件')
    return saved


def locate(cfg, key, path, prior):
    saved = publication(cfg, key)
    if prior and prior.get('path') and Path(prior['path']).is_file():
        old = Path(prior['path']).resolve()
        if not old.is_relative_to(Path(cfg.output_dir).resolve()):
            raise ValueError('旧片路径超出交付目录，已保留原文件')
        return old, dict(prior, sha256=prior.get('sha256') or (saved or {}).get('sha256'))
    if saved and Path(saved['path']).is_file():
        return Path(saved['path']), saved
    if path.exists():
        raise ValueError('同名文件没有匹配的发布记录，已保留原文件')
    return path, None


def verify(old, prior):
    identity = store.identity(old)
    if prior.get('output_identity') and prior['output_identity'] != identity:
        raise ValueError('登记后成片身份发生变化，已保留原文件')
    expected = prior.get('sha256')
    if expected and store.file_sha256(old) != expected:
        raise ValueError('成片内容与登记不符，已保留原文件')
    if not expected and not prior.get('output_identity'):
        raise ValueError('缺少成片归属依据，已保留原文件')
    return identity


def preserve_damaged(cfg, old, path, prior):
    if old != path.resolve():
        raise ValueError('旧片无法校验且目标路径有变化，已保留原文件')
    if not prior.get('output_identity'):
        raise ValueError('未确认损坏文件的归属，已保留原文件')
    backup = Path(cfg.state_dir) / 'backups' / 'damaged' / uuid.uuid4().hex / old.name
    backup.parent.mkdir(parents=True)
    shutil.copy2(old, backup)
    if store.file_sha256(backup) != store.file_sha256(old):
        raise ValueError('损坏文件备份不一致，已停止修复')


def _before_rename(cfg, key, old, revised, previous, count, sha):
    store.atomic_json(_record_path(cfg, key), dict(key=key, path=str(old), kill_count=previous, sha256=sha,
                                                   rename_to=str(revised), rename_count=count))


def rename_all(cfg, moves):
    completed = []
    try:
        for old, revised, identity, key, previous, count in moves:
            if revised.exists() or store.identity(old) != identity:
                raise ValueError('改名前成片或目标已变化，已保留原文件')
            sha = store.file_sha256(old)
            _before_rename(cfg, key, old, revised, previous, count, sha)
            old.rename(revised)
            completed.append((old, revised, key, previous, count, sha))
            record(cfg, key, revised, count, sha)
    except (OSError, ValueError):
        for old, revised, key, previous, count, sha in reversed(completed):
            if not old.exists() and revised.is_file() and store.file_sha256(revised) == sha:
                _before_rename(cfg, key, revised, old, count, previous, sha)
                revised.rename(old)
                record(cfg, key, old, previous, sha)
        raise
