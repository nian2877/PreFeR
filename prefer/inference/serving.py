"""Build only the caches needed by one validated, globally selected recipe."""
import torch
from types import SimpleNamespace
from .exact_scorer import ExactCachedScorer
from .kernels import RECIPES,CompressedScorer,CompressedPipeline,quantize


@torch.no_grad()
def build_inference(model,encoded_bank,recipe='coarse25'):
    cfg=RECIPES[recipe]
    exact=ExactCachedScorer(model,encoded_bank)
    half=torch.cat([torch.cat(tile,dim=1).half() for tile in exact.tiles],0)
    coarse=half[:,256:].contiguous() if cfg['fraction'] is not None else None
    bank,scales=quantize(half,cfg['group']) if cfg['group'] else (half,half)
    scorer=CompressedScorer(exact,bank,scales,coarse,recipe)
    return CompressedPipeline(scorer)


@torch.no_grad()
def from_cache(model, bank):
    if model.training or bank.dtype != torch.float16 or bank.ndim != 3 or tuple(bank.shape[1:]) != (288, 768) or not len(bank):
        raise ValueError('Expected an eval model and a nonempty FP16 gallery cache of shape (N, 288, 768).')
    if bank.device.type != 'cuda' or not bank.is_contiguous() or not torch.isfinite(bank).all():
        raise ValueError('Invalid gallery cache.')
    metadata = SimpleNamespace(model=model, device=bank.device, video_count=len(bank))
    scorer = CompressedScorer(metadata, bank, bank, bank[:, 256:].contiguous(), 'coarse25')
    return CompressedPipeline(scorer)
