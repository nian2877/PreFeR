"""The three-branch PreFeR model, with checkpoint-compatible parameter names."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .losses import balanced_positive_contrast, relational, ranking_loss


def bound(residual):
    """Smoothly bound each residual's Euclidean norm by 0.25."""
    return residual / torch.sqrt(1 + residual.square().sum(-1, keepdim=True) / .25**2)


class LocalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 768, bias=False)
        self.out = nn.Linear(256, 768, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, 4, 64).permute(2, 0, 3, 1, 4)
        logits = (q @ k.transpose(-1, -2)) / 8
        index = torch.arange(t, device=x.device)
        distance = (index[:, None] - index[None, :]).abs()
        attention = logits.masked_fill(distance > 8, -torch.inf).softmax(-1)
        context = (attention @ v).transpose(1, 2).reshape(b, t, 256)
        return F.normalize(x + bound(self.out(context)), dim=-1)


class PreFeR(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c = dict(config)
        seed, dim = self.c['seed'], 768
        self.av = nn.Parameter(torch.zeros(dim, dim))
        self.aq = nn.Parameter(torch.zeros(dim, dim))
        # Separate seed streams preserve the initialization of the research model.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1501 + 10000 * seed)
            self.lstm = nn.LSTM(dim, 384, batch_first=True, bidirectional=True)
            self.out = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.out.weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / .07)))
        # These two buffers retain compatibility with existing checkpoints.
        weights = .8 ** torch.arange(8, dtype=torch.float32)
        self.register_buffer('weights', weights / weights.sum())
        self.register_buffer('constant', torch.ones(dim) / math.sqrt(dim))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7183 + 10000 * seed)
            self.token_attention = nn.Linear(dim, 1)
            self.token_out = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.token_out.weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9217 + 10000 * seed)
            self.context_out = nn.Linear(3 * dim, dim, bias=False)
            nn.init.zeros_(self.context_out.weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19217 + 10000 * seed)
            self.slot_attention = nn.Parameter(F.normalize(torch.randn(4, dim), dim=-1))
            self.slot_out = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.slot_out.weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27183 + 10000 * seed)
        with torch.no_grad():
            self.log_scale.fill_(math.log(1 / self.c['tau_init']))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(91101 + 10000 * seed)
            self.local_encoder = LocalAttention()
        if self.c['dataset'] == 'qvhighlights':
            self.video_input = nn.Identity()
            self.text_input = nn.Identity()

    def map_video(self, x):
        return 2 * (x + F.linear(x, self.av))

    def query_state(self, raw, validate=True):
        mask = raw['mask'].bool()
        if validate and not bool(mask.any(1).all()):
            raise ValueError('Every query must contain at least one valid token.')
        if self.c['dataset'] == 'qvhighlights':
            raw = dict(raw, eos=self.text_input(F.normalize(raw['eos'], dim=-1)),
                       tokens=self.text_input(F.normalize(raw['tokens'], dim=-1)))
        tokens = F.normalize(raw['tokens'], dim=-1).masked_fill(~mask[..., None], 0)
        u = F.normalize(raw['eos'], dim=-1)
        attention = self.token_attention(tokens).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        residual = self.token_out((attention[..., None] * tokens).sum(1))
        u = F.normalize(u + residual, dim=-1)
        q = 2 * (u + F.linear(u, self.aq))
        logits = 8 * torch.einsum('bld,sd->bsl', tokens, self.slot_attention)
        weights = logits.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1)
        pooled = F.normalize(torch.einsum('bsl,bld->bsd', weights, tokens), dim=-1)
        slots = F.normalize(pooled + self.slot_out(u[:, None, :] - pooled), dim=-1)
        slots = 2 * (slots + F.linear(slots, self.aq))
        return u, q, slots

    def encode_branches(self, branches):
        if self.c['dataset'] == 'qvhighlights':
            branches = {k: (self.video_input(F.normalize(x, dim=-1)), p)
                        for k, (x, p) in branches.items()}
        bank = {}
        for name, (x, positions) in branches.items():
            u = F.normalize(x, dim=-1)
            u = F.normalize(u + self.out(self.lstm(u)[0]), dim=-1)
            if name == 'sample128':
                delta = positions[:, :, None] - positions[:, None, :]
                scales = u.new_tensor([1 / 64, 1 / 16, 1 / 4])
                contexts = [torch.bmm(torch.softmax(-.5 * (delta / s)**2, dim=-1), u) - u
                            for s in scales]
                u = F.normalize(u + bound(self.context_out(torch.cat(contexts, -1))), dim=-1)
            bank[name] = self.map_video(u)
        x = F.normalize(branches['sample128'][0], dim=-1)
        bank['local128'] = self.map_video(self.local_encoder(x))
        return bank

    @staticmethod
    def retrieval_scores(q, video):
        return torch.einsum('qd,vtd->qvt', F.normalize(q, dim=-1), F.normalize(video, dim=-1))

    def _score_block(self, q, slots, fine, local, coarse):
        frame_scores = self.retrieval_scores(q, fine)
        coarse_score = self.retrieval_scores(q, coarse).max(-1).values
        n, k, d = slots.shape
        detail_scores = self.retrieval_scores(slots.reshape(-1, d), local)
        detail_scores = detail_scores.reshape(n, k, len(local), local.shape[1])
        frame_score = frame_scores.max(-1).values
        detail_score = detail_scores.max(-1).values.mean(1)
        # Preserve the original floating-point operation order.
        return .5 * (.75 * frame_score + .25 * detail_score) + .5 * coarse_score

    def score(self, q, bank, qchunk=32, vchunk=64, slot_queries=None, **unused):
        if slot_queries is None or slot_queries.shape[1] != 4:
            raise ValueError('Four content queries are required.')
        rows = []
        for i in range(0, len(q), qchunk):
            cols = []
            for j in range(0, len(bank['mean32']), vchunk):
                args = (q[i:i+qchunk], slot_queries[i:i+qchunk],
                        bank['sample128'][j:j+vchunk], bank['local128'][j:j+vchunk],
                        bank['mean32'][j:j+vchunk])
                value = (checkpoint(self._score_block, *args, use_reentrant=False)
                         if self.training and torch.is_grad_enabled() else self._score_block(*args))
                cols.append(value)
            rows.append(torch.cat(cols, 1))
        return torch.cat(rows, 0)

    def forward(self, branches, raw, positive_video_index, aux_factor=0.,
                hard_active=False, ambiguity=None):
        parts = [self.query_state({k: v[i:i+128] for k, v in raw.items()})
                 for i in range(0, len(raw['eos']), 128)]
        _, q, slots = (torch.cat([p[k] for p in parts]) for k in range(3))
        scores = self.score(q, self.encode_branches(branches), slot_queries=slots)
        loss, info = balanced_positive_contrast(self.log_scale.exp() * scores,
                                                positive_video_index, return_info=True)
        self.last_losses = {'retrieval_loss': float(loss.detach()), **info}
        if aux_factor > 0:
            teacher = raw['tc_teacher_eos'] if self.c['dataset'] == 'qvhighlights' else raw['eos']
            distance, angle = relational(q, teacher, 4)
            loss = loss + aux_factor * (self.c['tc_distance'] * distance + self.c['tc_angle'] * angle)
            self.last_losses.update(tc_distance=float(distance.detach()), tc_angle=float(angle.detach()))
        if hard_active:
            hard, details = ranking_loss(scores, positive_video_index, ambiguity)
            loss = loss + self.c['hard_loss_weight'] * hard
            self.last_losses.update(hard_loss=float(hard.detach()), **details)
        return loss

    @torch.no_grad()
    def constrain(self):
        self.log_scale.clamp_(0, math.log(100))
