"""Portable readers for released frozen video and text features."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .utils import read, verify_file


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite input feature.')
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm <= 1e-12).any():
        raise ValueError('Zero input feature.')
    return x / norm


def temporal_branches(raw, qvh=False):
    if raw.ndim != 2 or len(raw) == 0:
        raise ValueError(f'Expected nonempty frame features, received {raw.shape}.')
    if qvh:
        if raw.shape[1] not in (512, 2816):
            raise ValueError('QVHighlights expects CLIP-512 or SlowFast+CLIP-2816 features.')
        raw = raw[:, -512:]
    elif raw.shape[1] != 768:
        raise ValueError('CLIP-L/14 features must have dimension 768.')
    n = len(raw)
    index = lambda count: np.minimum(n - 1, ((np.arange(count) + .5) * n / count).astype(np.int64))
    fine, mid = index(128), index(32)
    normalized = unit(raw)
    edges = np.floor(np.arange(33) * n / 32).astype(np.int64)
    values, positions = [], []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        value = normalized[a:b].mean(0) if b > a else normalized[mid[i]]
        if np.linalg.norm(value) <= 1e-12:
            value = normalized[mid[i]]
        values.append(value)
        positions.append((a + b) / (2 * n) if b > a else (mid[i] + .5) / n)
    # Match the historical normalization order on both input protocols.
    frames = normalized[fine] if qvh else unit(raw[fine])
    coarse = unit(np.stack(values))
    if qvh:
        frames, coarse = (np.pad(x, ((0, 0), (0, 256))) for x in (frames, coarse))
    return {'sample128': (frames, ((fine + .5) / n).astype(np.float32)),
            'mean32': (coarse, np.asarray(positions, np.float32))}


class Store:
    def __init__(self, data_root, dataset, role):
        if role not in ('train', 'validation', 'evaluation'):
            raise ValueError(f'Unknown split: {role}')
        self.dataset, self.role = dataset, role
        self.root = Path(data_root).resolve() / dataset / 'prepared'
        manifest_path = self.root / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'Run prepare_data.py --dataset {dataset} --data-root {data_root} first.')
        cfg = read(manifest_path)
        if cfg['dataset'] != dataset:
            raise ValueError('Dataset manifest mismatch.')
        if cfg.get('format_version') != 2:
            raise ValueError('Run prepare_data.py again to update the dataset manifest.')
        if dataset == 'tvr':
            validation = cfg['roles']['validation']
            evaluation = cfg['roles']['evaluation']
            if (validation != evaluation or len(validation['query_ids']) != 10895
                    or len(validation['video_ids']) != 2179):
                raise ValueError('Run prepare_data.py --dataset tvr to use the full validation split.')
        for key, expected in cfg['feature_files'].items():
            verify_file(self.root / cfg[key], expected)
        item = cfg['roles'][role]
        self.qids, self.videos = item['query_ids'], item['video_ids']
        vi = {v: i for i, v in enumerate(self.videos)}
        self.positive = np.asarray([vi[q.split('#')[0]] for q in self.qids], np.int64)
        self.by_video = [[] for _ in self.videos]
        for i, v in enumerate(self.positive):
            self.by_video[v].append(i)
        self.vh = h5py.File(self.root / cfg['video_h5'], 'r')
        try:
            self.th = h5py.File(self.root / cfg['text_h5'], 'r')
            self.original_eos = torch.from_numpy(np.stack([unit(self.th[q][-1]) for q in self.qids]))
            if dataset == 'qvhighlights':
                self.clip_projection = np.load(self.root / cfg['text_projection'], allow_pickle=False)
                self.clip_queries = torch.from_numpy(np.stack([
                    unit(self.th[q].attrs['clip_pooler_output']) if 'clip_pooler_output' in self.th[q].attrs
                    else unit(np.asarray(self.th[q][-1], np.float32) @ self.clip_projection)
                    for q in self.qids]))
                self.queries = F.pad(self.clip_queries, (0, 256))
            else:
                self.clip_queries = self.queries = self.original_eos
        except BaseException:
            self.close()
            raise
        self.cache = {}
        self.fingerprint = cfg['fingerprint']

    def feature_key(self, video):
        return video[2:] if self.dataset == 'activitynet' and video.startswith('v_') else video

    def clip_frames(self, video):
        x = self.vh[self.feature_key(video)][...]
        return x[:, -512:] if self.dataset == 'qvhighlights' else x

    def video_batch(self, rows, device):
        values = []
        for row in rows:
            row = int(row)
            if row not in self.cache:
                self.cache[row] = temporal_branches(self.vh[self.feature_key(self.videos[row])][...],
                                                   self.dataset == 'qvhighlights')
            values.append(self.cache[row])
        return {k: tuple(torch.from_numpy(np.stack([v[k][j] for v in values])).to(device)
                         for j in (0, 1)) for k in values[0]}

    def query_batch(self, rows, device):
        rows = np.asarray(rows, np.int64)
        if self.dataset == 'qvhighlights':
            values = [np.pad(unit(self.th[self.qids[i]][...] @ self.clip_projection), ((0, 0), (0, 256)))
                      for i in rows]
        else:
            values = [unit(self.th[self.qids[i]][...]) for i in rows]
        length = max(map(len, values))
        tokens = np.zeros((len(rows), length, 768), np.float32)
        mask = np.zeros((len(rows), length), bool)
        for i, value in enumerate(values):
            tokens[i, :len(value)] = value
            mask[i, :len(value)] = True
        raw = dict(eos=self.queries[rows].to(device), tokens=torch.from_numpy(tokens).to(device),
                   mask=torch.from_numpy(mask).to(device))
        if self.dataset == 'qvhighlights':
            raw['tc_teacher_eos'] = self.original_eos[rows].to(device)
        return raw

    def close(self):
        for name in ('vh', 'th'):
            if hasattr(self, name):
                getattr(self, name).close()


def groups(n, seed, epoch, graph=None):
    order = np.random.RandomState(seed + epoch * 1009).permutation(n)[:n // 128 * 128]
    if graph is None:
        for j in range(0, len(order), 128):
            yield order[j:j+128], 0
        return
    remaining, priority, cursor = set(map(int, order)), list(map(int, order)), 0
    rng = np.random.RandomState(seed + epoch * 1009 + 7919)

    def take():
        nonlocal cursor
        while priority[cursor] not in remaining:
            cursor += 1
        value = priority[cursor]
        cursor += 1
        remaining.remove(value)
        return value

    while remaining:
        anchors = [take() for _ in range(64)]
        others, hits = [], 0
        for anchor in anchors:
            near = [int(v) for v in graph[anchor] if int(v) in remaining]
            if near:
                value = near[int(rng.randint(len(near)))]
                remaining.remove(value)
                hits += 1
            else:
                value = take()
            others.append(value)
        yield np.asarray(anchors + others, np.int64), hits


def batches(store, seed, epoch, graph=None):
    for videos, hits in groups(len(store.videos), seed, epoch, graph):
        queries = np.asarray([q for v in videos for q in store.by_video[int(v)]], np.int64)
        positives = np.repeat(np.arange(128), [len(store.by_video[int(v)]) for v in videos])
        yield videos, queries, positives, hits
