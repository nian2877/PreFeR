"""Small runtime utilities shared by training, preparation and evaluation."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path):
    """Content identity survives moving a prepared dataset to another machine."""
    path = Path(path)
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'Input changed while hashing: {path}')
    return dict(size=after.st_size, mtime_ns=after.st_mtime_ns, sha256=digest)


def verify_file(path, expected):
    path = Path(path)
    stat = path.stat()
    if stat.st_size == expected['size'] and stat.st_mtime_ns == expected['mtime_ns']:
        return
    if stat.st_size != expected['size'] or sha(path) != expected['sha256']:
        raise ValueError(f'Prepared input changed: {path}. Rerun prepare_data.py before using it.')


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def event(path, **values):
    record = {'time': time.time(), **values}
    line = json.dumps(record, allow_nan=False)
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    if values.get('event') != 'mining_queries':
        print(line, flush=True)


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)


def update(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss.')
    loss.backward()
    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise FloatingPointError('Non-finite gradient.')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    model.constrain()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Non-finite model parameter.')
    return float(norm)


def metrics(ranks):
    recalls = 100 * (np.asarray(ranks)[:, None] <= np.array([1, 5, 10, 100])).mean(0)
    return dict(zip(('R@1', 'R@5', 'R@10', 'R@100', 'SumR'),
                    [*recalls.tolist(), float(recalls.sum())]))
