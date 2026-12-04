
import time
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .utils import metrics, atomic_checkpoint


@torch.no_grad()
def gallery(model, store):
    bank = {}
    for start in range(0, len(store.videos), 32):
        encoded = model.encode_branches(store.video_batch(
            np.arange(start, min(start + 32, len(store.videos))), 'cuda'))
        for name, values in encoded.items():
            if name not in bank:
                bank[name] = torch.empty((len(store.videos), *values.shape[1:]),
                                        device=values.device, dtype=values.dtype)
            bank[name][start:start+len(values)].copy_(values)
    return bank


def from_ranks(store, ranks, top1, seconds, backend):
    hits = {str(k): int(np.sum(np.asarray(ranks) <= k)) for k in (1, 5, 10, 100)}
    return dict(role=store.role, backend=backend, query_ids=store.qids, video_ids=store.videos,
                positive_indices=store.positive.tolist(), ranks=ranks, top1=top1,
                metrics=metrics(ranks), hits=hits, sum_hits=sum(hits.values()), seconds=seconds)


@torch.no_grad()
def evaluate_exact(model, store):
    model.eval()
    torch.cuda.synchronize()
    started = time.perf_counter()
    bank, ranks, tops = gallery(model, store), [], []
    for start in range(0, len(store.qids), 128):
        _, q, slots = model.query_state(store.query_batch(
            np.arange(start, min(start + 128, len(store.qids))), 'cuda'))
        scores = model.score(q, bank, slot_queries=slots)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Non-finite retrieval scores.')
        order = torch.argsort(scores, descending=True, stable=True)
        positives = torch.as_tensor(store.positive[start:start+len(q)], device='cuda')
        ranks.extend(((order == positives[:, None]).long().argmax(1) + 1).cpu().tolist())
        tops.extend(order[:, 0].cpu().tolist())
    torch.cuda.synchronize()
    return from_ranks(store, ranks, tops, time.perf_counter() - started, f'exact_{store.role}')


@torch.no_grad()
def evaluate_accelerated(model, store, cache_dir=None):
    from .inference import build_inference
    from .inference.serving import from_cache
    model.eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    digest = hashlib.sha256(json.dumps(dict(config=model.c, data=store.fingerprint,
                                            videos=store.videos, format='coarse25-v1'), sort_keys=True).encode())
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    key = digest.hexdigest()
    cache = Path(cache_dir) / (key + '.pt') if cache_dir else None
    reused = cache is not None and cache.is_file()
    if reused:
        saved = torch.load(cache, map_location='cpu', weights_only=False)
        if saved['key'] != key or len(saved['bank']) != len(store.videos):
            raise ValueError('Gallery cache metadata mismatch. Remove this cache file and rerun.')
        engine = from_cache(model, saved['bank'].cuda())
        del saved
    else:
        bank = gallery(model, store)
        engine = build_inference(model, bank)
        del bank
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            atomic_checkpoint(cache, dict(key=key, bank=engine.scorer.bank.cpu()))
    torch.cuda.synchronize()
    index_seconds = time.perf_counter() - start
    ranks, tops = [], []
    for i in range(len(store.qids)):
        raw = store.query_batch([i], 'cuda')
        scores, order = engine(raw)
        positive = int(store.positive[i])
        if not torch.isfinite(scores[0, positive]):
            rank = len(store.videos) + 1
        else:
            rank = int((order[0] == positive).long().argmax()) + 1
        ranks.append(rank)
        tops.append(int(order[0, 0]))
        if (i + 1) % 1000 == 0:
            print(f'Evaluated {i + 1}/{len(store.qids)} queries', flush=True)
    torch.cuda.synchronize()
    result = from_ranks(store, ranks, tops, time.perf_counter() - start, 'coarse25')
    result.update(index_seconds=index_seconds, candidate_count=engine.scorer.count,
                  graph_capture_seconds=engine.capture_seconds, graph_capture_count=engine.capture_count,
                  cache_reused=reused, cache_key=key)
    return result
