"""Exact streamed hard-negative mining and frozen-feature ambiguity guard."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import utils as core
from .utils import write_new, sha
from .data import unit

class Ambiguity:

    def __init__(self, st, out):
        assert st.role == 'train'
        self.st = st
        self.q = F.normalize(st.clip_queries.float(), dim=-1)
        means = []
        for v in st.videos:
            means.append(unit(st.clip_frames(v)).mean(0))
        means = torch.from_numpy(np.stack(means))
        self.qcommon = self.q @ means.mean(0)
        self.vcommon = means @ self.q.mean(0)
        self.qt = torch.quantile(self.qcommon, 0.75)
        self.vt = torch.quantile(self.vcommon, 0.75)
        core.atomic_json(out / 'ambiguity_statistics.json', dict(query_threshold=float(self.qt), video_threshold=float(self.vt), queries=len(self.q), videos=len(means), definition='video-balanced mean normalized raw-frame cosine'))

    @torch.no_grad()
    def flags(self, qids, vids, positive):
        q = self.q[qids].cuda()
        scores = []
        for v in vids:
            frames = torch.from_numpy(unit(self.st.clip_frames(self.st.videos[int(v)]))).cuda()
            scores.append((q @ frames.T).max(1).values)
        sim = torch.stack(scores, 1)
        p = torch.as_tensor(positive, device='cuda')
        flags = sim >= sim.gather(1, p[:, None]) - 0.02
        flags &= (self.qcommon[qids] > self.qt).cuda()[:, None]
        flags &= (self.vcommon[vids] > self.vt).cuda()[None, :]
        flags.scatter_(1, p[:, None], False)
        return flags

@torch.no_grad()
def video_block(m, st, start, end):
    parts = {}
    for i in range(start, end, 32):
        b = m.encode_branches(st.video_batch(np.arange(i, min(i + 32, end)), 'cuda'))
        keep = ('mapped_basis', 'raw_gram', 'mapped_gram', 'mean32', 'local128') if 'mapped_basis' in b else ('sample128', 'mean32', 'local128', 'rawfine', 'rawcoarse', 'coarse_index')
        for k in keep:
            if k in b:
                parts.setdefault(k, []).append(b[k])
    return {k: torch.cat(v) for k, v in parts.items()}

@torch.no_grad()
def query_cache(m, st, out=None, epoch=0):
    result = None
    for i in range(0, len(st.qids), 128):
        vals = m.query_state(st.query_batch(np.arange(i, min(i + 128, len(st.qids))), 'cuda'))
        if result is None:
            result = tuple((torch.empty((len(st.qids), *v.shape[1:]), device='cuda', dtype=v.dtype) for v in vals))
        for dst, v in zip(result, vals):
            dst[i:i + len(v)].copy_(v)
        if out is not None and i % 4096 == 0:
            core.event(out / 'events.jsonl', event='mining_queries', epoch=epoch, queries_done=i)
    return result

def score(m, cache, ids, bank):
    u, q, s = (x[ids] for x in cache)
    return m.score(q, bank, qchunk=256, vchunk=256, slot_queries=s, gate_features=u)

def merge32(values, indices, new_values, new_indices, k):
    v = torch.cat((values, new_values), 1)
    ix = torch.cat((indices, new_indices), 1)
    keep = torch.argsort(v, dim=1, descending=True, stable=True)[:, :k]
    return (v.gather(1, keep), ix.gather(1, keep))

@torch.no_grad()
def mine_exact(m, st, out, epoch, video_chunk=256, anchor_chunk=32, block_limit=None):
    assert st.role == 'train'
    path = out / f'neighbors_{epoch:02d}.npz'
    if path.exists():
        d = np.load(path)
        assert d['video_ids'].tolist() == st.videos
        return d['neighbors']
    started = time.time()
    m.eval()
    nv = len(st.videos)
    k = min(32, nv - 1)
    assert k > 0
    cache = query_cache(m, st, out, epoch)
    pos = torch.empty(len(st.qids), device='cuda')
    for a in range(0, nv, video_chunk):
        end = min(a + video_chunk, nv)
        bank = video_block(m, st, a, end)
        for i in range(a, end, anchor_chunk):
            ids = np.asarray([q for v in range(i, min(i + anchor_chunk, end)) for q in st.by_video[v]], np.int64)
            idx = torch.as_tensor(ids, device='cuda')
            sc = score(m, cache, idx, bank)
            target = torch.as_tensor(st.positive[ids] - a, device='cuda')
            pos[idx] = sc.gather(1, target[:, None]).flatten()
        del bank
        core.event(out / 'events.jsonl', event='mining_positives', epoch=epoch, videos_done=end, seconds=time.time() - started)
    assert torch.isfinite(pos).all()
    caps = max(map(len, st.by_video))
    query_ids = np.zeros((nv, caps), np.int64)
    valid = np.zeros((nv, caps), bool)
    for i, ids in enumerate(st.by_video):
        query_ids[i, :len(ids)] = ids
        query_ids[i, len(ids):] = ids[0]
        valid[i, :len(ids)] = True
    query_ids = torch.from_numpy(query_ids).cuda()
    valid = torch.from_numpy(valid).cuda()
    best = torch.full((nv, k), -torch.inf, device='cuda')
    best_ids = torch.full((nv, k), -1, dtype=torch.long, device='cuda')
    negative_started = time.time()
    blocks = 0
    for a in range(0, nv, video_chunk):
        end = min(a + video_chunk, nv)
        bank = video_block(m, st, a, end)
        vids = torch.arange(a, end, device='cuda')
        for i in range(0, nv, anchor_chunk):
            stop = min(i + anchor_chunk, nv)
            ids = query_ids[i:stop]
            sc = score(m, cache, ids.flatten(), bank)
            gaps = (sc - pos[ids.flatten(), None]).reshape(stop - i, caps, end - a).masked_fill(~valid[i:stop, :, None], -torch.inf).amax(1)
            gaps.masked_fill_(torch.arange(i, stop, device='cuda')[:, None] == vids[None, :], -torch.inf)
            take = torch.argsort(gaps, descending=True, stable=True)[:, :min(k, end - a)]
            vals = gaps.gather(1, take)
            b, ix = merge32(best[i:stop], best_ids[i:stop], vals, take + a, k)
            best[i:stop] = b
            best_ids[i:stop] = ix
        del bank
        blocks += 1
        torch.cuda.synchronize()
        core.event(out / 'events.jsonl', event='mining', epoch=epoch, candidate_videos_done=end, total_videos=nv, blocks=blocks, seconds=time.time() - started, negative_seconds=time.time() - negative_started, peak_memory=torch.cuda.max_memory_allocated())
        if block_limit is not None and blocks >= block_limit:
            return dict(blocks=blocks, seconds=time.time() - started, negative_seconds=time.time() - negative_started, total_blocks=(nv + video_chunk - 1) // video_chunk, peak_memory=torch.cuda.max_memory_allocated())
    assert torch.isfinite(best).all() and (best_ids >= 0).all()
    assert not (best_ids == torch.arange(nv, device='cuda')[:, None]).any()
    graph = best_ids.cpu().numpy()
    with path.open('xb') as f:
        np.savez(f, neighbors=graph, video_ids=np.asarray(st.videos))
    write_new(out / f'neighbors_{epoch:02d}.json', dict(epoch=epoch, sha256=sha(path), seconds=time.time() - started, exact_full_training_gallery=True, videos=nv, video_chunk=video_chunk, anchor_chunk=anchor_chunk, query_cache_bytes=sum((x.numel() * x.element_size() for x in cache)), peak_memory=torch.cuda.max_memory_allocated()))
    return graph
