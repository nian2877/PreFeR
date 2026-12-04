"""Fixed model settings and dataset-specific training recipes."""

from pathlib import Path
import yaml

FIXED = dict(
    slot_count=4, score_weights=[.375, .125, .5], retrieval_metric='cosine',
    score_readout='independent', reencoder='none', sentence_pool=True,
    sentence_bound=False, content_residual='unbounded', content_query=True,
)


def load_config(path, seed=None):
    with Path(path).open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get('dataset') not in ('activitynet', 'charades', 'tvr', 'qvhighlights'):
        raise ValueError('Choose one of the four released dataset configurations.')
    config.update(FIXED)
    if seed is not None:
        config['seed'] = seed
    if not isinstance(config['seed'], int) or not 0 <= config['seed'] < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32).')
    if config['batch_videos'] != 128:
        raise ValueError('The released training recipe uses 128 videos per batch.')
    if config['max_epochs'] < 1 or config['patience'] < 1 or config['lr'] <= 0:
        raise ValueError('Invalid training configuration.')
    return config


def auxiliary_factor(epoch, step, steps):
    return min(1., max(0., ((epoch - 1) * steps + step - 1 - 2 * steps) / (3 * steps)))


def lr_factor(step, steps, config):
    import math
    if config['scheduler'] == 'constant':
        return 1.
    warmup = config['warmup_epochs'] * steps
    if step < warmup:
        return .1 + .9 * step / max(1, warmup - 1)
    progress = (step - warmup) / max(1, config['max_epochs'] * steps - warmup - 1)
    return config['min_lr_ratio'] + (1 - config['min_lr_ratio']) * .5 * (1 + math.cos(math.pi * progress))
