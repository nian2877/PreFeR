"""Capture query adaptation, scoring and stable sorting in one graph.

Fixed original PreFeR inference only; FP32, TF32/autocast disabled. One serialized
CUDA stream per instance. Shape-specialized graphs never pad query tokens.
"""
from collections import OrderedDict
import time
import torch
from torch.nn import functional as F
from .exact_scorer import ExactCachedScorer


def query_state_capture(model, raw):
    return model.query_state(raw, validate=False)


class PipelineGraph:
    def __init__(self, scorer, max_graphs=128):
        if not isinstance(scorer, ExactCachedScorer):
            raise TypeError('A normalized exact scorer is required')
        self.scorer = scorer
        self.model = scorer.model
        c = self.model.c
        expected = dict(reencoder='none', sentence_pool=True, sentence_bound=False,
                        content_residual='unbounded', content_query=True)
        if any(c.get(k) != v for k, v in expected.items()) or c.get('text_route', 'both') != 'both':
            raise ValueError('Only the audited original query encoder is supported')
        if self.model.training or scorer.device.type != 'cuda' or max_graphs < 1:
            raise ValueError('Requires eval mode, CUDA and positive graph capacity')
        self.graphs = OrderedDict()
        self.max_graphs = max_graphs
        self.capture_seconds = 0.
        self.capture_count = 0
        self.stream_id = torch.cuda.current_stream(scorer.device).cuda_stream

    def _validate(self, raw):
        if self.model.training or torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('Requires eval mode, FP32, disabled autocast and TF32')
        if torch.cuda.current_stream(self.scorer.device).cuda_stream != self.stream_id:
            raise RuntimeError('Use one serialized CUDA stream per instance')
        eos, tokens, mask = (raw[k] for k in ('eos', 'tokens', 'mask'))
        d = 768
        if (eos.ndim != 2 or tokens.ndim != 3 or mask.ndim != 2 or not len(eos)
                or eos.shape != (len(eos), d) or tokens.shape != (*mask.shape, d)
                or mask.shape[0] != len(eos)):
            raise ValueError('Invalid query shapes')
        if any(x.device != self.scorer.device or not x.is_contiguous() for x in (eos, tokens, mask)):
            raise ValueError('Use contiguous inputs on the gallery CUDA device')
        if eos.dtype != torch.float32 or tokens.dtype != torch.float32 or mask.dtype != torch.bool:
            raise ValueError('Requires FP32 features and boolean masks')
        if not bool(mask.any(1).all()):
            raise ValueError('Every query must contain an unmasked token')

    def _compute(self, raw):
        _, q, slots = query_state_capture(self.model, raw)
        scores = ExactCachedScorer.__call__(self.scorer, q, slots)
        order = scores.argsort(dim=1, descending=True, stable=True)
        return scores, order

    @torch.no_grad()
    def _capture(self, raw, key):
        torch.cuda.synchronize(self.scorer.device)
        start = time.perf_counter()
        if len(self.graphs) >= self.max_graphs:
            self.graphs.popitem(last=False)
        static = {k:raw[k].clone() for k in ('eos', 'tokens', 'mask')}
        stream = torch.cuda.Stream(device=self.scorer.device)
        stream.wait_stream(torch.cuda.current_stream(self.scorer.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._compute(static)
        torch.cuda.current_stream(self.scorer.device).wait_stream(stream)
        torch.cuda.synchronize(self.scorer.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = self._compute(static)
        torch.cuda.synchronize(self.scorer.device)
        self.graphs[key] = graph, static, outputs
        self.capture_seconds += time.perf_counter() - start
        self.capture_count += 1

    @torch.no_grad()
    def __call__(self, raw):
        self._validate(raw)
        key = tuple(raw['tokens'].shape)
        if key not in self.graphs:
            self._capture(raw, key)
        graph, static, outputs = self.graphs[key]
        self.graphs.move_to_end(key)
        for name, value in static.items():
            value.copy_(raw[name])
        graph.replay()
        return tuple(x.clone() for x in outputs)
