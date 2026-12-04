"""FP32 exhaustive PreFeR scorer with reusable, normalized gallery tiles.

Inference only. Rebuild after changing weights, gallery, precision or device.
No model parameters, candidate pruning, score weights or tie rules are changed.
"""
import torch
from torch.nn import functional as F


class ExactCachedScorer:
    @torch.no_grad()
    def __init__(self, model, bank):
        c = model.c
        if model.training:
            raise ValueError('Call model.eval() before preparing the gallery')
        if (c.get('retrieval_metric') != 'cosine'
                or c.get('score_readout') != 'independent'
                or c.get('learn_score_weights', False)):
            raise ValueError('Only fixed-weight independent cosine readout is supported')
        if c['score_weights'] != [.375, .125, .5]:
            raise ValueError('This audited implementation requires original fusion weights')
        self.model = model
        self.slot_count = c['slot_count']
        self.video_count = len(bank['mean32'])
        self.device = bank['mean32'].device
        if not self.video_count:
            raise ValueError('Gallery must be nonempty')
        self.tiles = []
        for start in range(0, self.video_count, 64):
            tile = []
            for name in ('sample128', 'local128', 'mean32'):
                x = bank[name]
                if (x.dtype != torch.float32 or x.device != self.device
                        or x.ndim != 3 or len(x) != self.video_count):
                    raise ValueError('Gallery branches must be aligned FP32 tensors')
                # Preserve the native normalization tile and reduction dimension.
                tile.append(F.normalize(x[start:start + 64], dim=-1))
            self.tiles.append(tuple(tile))

    @torch.no_grad()
    def __call__(self, q, slots):
        if self.model.training:
            raise RuntimeError('Cached scoring cannot be used during training')
        if (q.dtype != torch.float32 or slots.dtype != torch.float32
                or q.device != self.device or slots.device != self.device
                or slots.shape != (len(q), self.slot_count, q.shape[-1])):
            raise ValueError('Queries must match the FP32 gallery and slot shape')
        if not len(q):
            return q.new_empty((0, self.video_count))
        rows = []
        for start in range(0, len(q), 32):
            qq = F.normalize(q[start:start + 32], dim=-1)
            ss = slots[start:start + 32]
            n, k, d = ss.shape
            ss = F.normalize(ss.reshape(-1, d), dim=-1)
            cols = []
            for fine, local, coarse in self.tiles:
                sf = torch.einsum('qd,vtd->qvt', qq, fine).max(-1).values
                sc = torch.einsum('qd,vtd->qvt', qq, coarse).max(-1).values
                sl = torch.einsum('qd,vtd->qvt', ss, local)
                sl = sl.reshape(n, k, len(local), local.shape[1]).max(-1).values.mean(1)
                cols.append(.5 * (.75 * sf + .25 * sl) + .5 * sc)
            rows.append(torch.cat(cols, 1))
        return torch.cat(rows, 0)
