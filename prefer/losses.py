"""Balanced contrast, text relations and ambiguity-aware hard ranking."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def balanced_positive_contrast(logits, positive, return_info=False):
    pos = torch.as_tensor(positive, device=logits.device, dtype=torch.long)
    nq, nv = logits.shape
    assert nv > 1 and pos.shape == (nq,) and bool(((pos >= 0) & (pos < nv)).all())
    mask = F.one_hot(pos, nv).bool()
    counts = mask.sum(0).to(logits.dtype)
    assert bool((counts > 0).all())
    qloss = -logits.log_softmax(1).gather(1, pos[:, None]).squeeze(1)
    t2v = (mask.to(logits.dtype).T @ qloss / counts).mean()
    balanced = logits - counts[pos].log()[:, None]
    negative_logsum = torch.logsumexp(balanced.masked_fill(mask, -torch.inf), dim=0)
    target = logits.gather(1, pos[:, None]).squeeze(1)
    per_positive = F.softplus(negative_logsum[pos] - target)
    v2t = (mask.to(logits.dtype).T @ per_positive / counts).mean()
    loss = 0.5 * (t2v + v2t)
    if not return_info:
        return loss
    with torch.no_grad():
        old_v2t = -(logits.log_softmax(0) * (mask / counts)).sum(0).mean()
        positive_mass = (logits.softmax(0) * mask).sum(0).mean()
    return (loss, dict(t2v_loss=float(t2v.detach()), bpc_v2t_loss=float(v2t.detach()), original_v2t_loss=float(old_v2t), positive_mass=float(positive_mass), captions_min=int(counts.min()), captions_max=int(counts.max())))

def pdist(x):
    x2 = x.pow(2).sum(1)
    res = (x2.unsqueeze(1) + x2.unsqueeze(0) - 2 * x @ x.T).clamp(min=1e-12).sqrt()
    res = res.clone()
    res[torch.arange(len(x), device=x.device), torch.arange(len(x), device=x.device)] = 0
    return res

def relational(student, teacher, chunk=4):
    teacher = teacher.detach()
    with torch.no_grad():
        td = pdist(teacher)
        td = td / td[td > 0].mean()
    sd = pdist(student)
    sd = sd / sd[sd > 0].mean()
    ld = F.smooth_l1_loss(sd, td)

    def block(s, t, anchor_s, anchor_t):
        v = F.normalize(s[None] - anchor_s[:, None], p=2, dim=2)
        with torch.no_grad():
            w = F.normalize(t[None] - anchor_t[:, None], p=2, dim=2)
            target = torch.bmm(w, w.transpose(1, 2))
        return F.smooth_l1_loss(torch.bmm(v, v.transpose(1, 2)), target, reduction='sum')
    la = student.new_zeros(())
    for i in range(0, len(student), chunk):
        args = (student, teacher, student[i:i + chunk], teacher[i:i + chunk])
        la = la + (checkpoint(block, *args, use_reentrant=False) if torch.is_grad_enabled() and student.requires_grad else block(*args))
    la = la / len(student) ** 3
    if not torch.isfinite(ld + la):
        raise FloatingPointError('nonfinite TCPL')
    return (ld, la)

def ranking_loss(scores, pos, ambiguity=None, margin_scale=1.0):
    mask = F.one_hot(pos, scores.shape[1]).bool()
    neg = scores.masked_fill(mask, -torch.inf)
    k = min(4, scores.shape[1] - 1)
    if not k:
        return (scores.sum() * 0, dict(ambiguous_hard=0, hard_pairs=0))
    vals, idx = neg.topk(k, dim=1)
    valid = torch.isfinite(vals)
    flags = torch.zeros_like(valid) if ambiguity is None else ambiguity.gather(1, idx)
    margin = margin_scale * torch.where(flags, 0.1, 0.2)
    weight = torch.where(flags, 0.25, 1.0)
    term = weight * F.relu(margin + vals - scores.gather(1, pos[:, None]))
    return (torch.where(valid, term, 0).sum() / valid.sum().clamp_min(1), dict(ambiguous_hard=int((flags & valid).sum()), hard_pairs=int(valid.sum())))
