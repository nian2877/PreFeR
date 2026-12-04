"""Single-GPU training with exact validation and resumable epoch checkpoints."""

import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import auxiliary_factor, lr_factor
from .data import Store, batches
from .evaluation import evaluate_exact
from .mining import Ambiguity, mine_exact
from .model import PreFeR
from .utils import atomic_checkpoint, atomic_json, event, seed_all, update, read


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train(config, data_root, output_dir, resume=None, stop_after_epoch=None):
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires an NVIDIA GPU and the CUDA PyTorch build from requirements.txt.')
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError('Output directory is not empty. Choose a new directory or pass --resume outputs/.../last.pt.')
    output.mkdir(parents=True, exist_ok=True)
    seed_all(config['seed'])
    tr = Store(data_root, config['dataset'], 'train')
    va = Store(data_root, config['dataset'], 'validation')
    try:
        if set(tr.videos) & {q.split('#')[0] for q in va.qids}:
            raise ValueError('Training and validation videos overlap.')
        steps = len(tr.videos) // 128
        if steps == 0:
            raise ValueError('Training requires at least 128 videos.')
        model = PreFeR(config).cuda()
        optimizer = torch.optim.AdamW([
            dict(params=[p for name, p in model.named_parameters() if name != 'log_scale'],
                 lr=config['lr'], weight_decay=config['weight_decay']),
            dict(params=[model.log_scale], lr=config['lr'] * config['temperature_lr_multiplier'], weight_decay=0.),
        ])
        base_lrs = [group['lr'] for group in optimizer.param_groups]
        first = updates = exposure = 0
        graph = best = best_state = None
        if resume:
            state = torch.load(resume, map_location='cpu', weights_only=False)
            if state.get('config') != config or state.get('data_fingerprint') != tr.fingerprint:
                raise ValueError('Resume configuration or dataset differs from the checkpoint.')
            if 'optimizer' not in state:
                raise ValueError('Resume from last.pt, not best.pt.')
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            first, updates, exposure = state['epoch'], state['updates'], state['exposure']
            graph, best, best_state = state['graph'], state['best'], state['best_state']
            torch.set_rng_state(state['rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
            np.random.set_state(state['numpy_rng'])
            random.setstate(state['python_rng'])
            del state
        if first >= config['max_epochs'] or (best and first - best['epoch'] >= config['patience']):
            print('This run has already completed.', flush=True)
            return
        atomic_json(output / 'config.json', config)
        ambiguity = Ambiguity(tr, output)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        status = 'completed'
        for epoch in range(first + 1, config['max_epochs'] + 1):
            epoch_start = time.perf_counter()
            if epoch >= 3 and (epoch - 3) % 5 == 0:
                graph = mine_exact(model, tr, output, epoch, video_chunk=128, anchor_chunk=16)
            model.train()
            losses, seen, shown = [], [], 0
            for step, (videos, queries, positives, hits) in enumerate(batches(tr, config['seed'], epoch - 1, graph), 1):
                flags = ambiguity.flags(queries, videos, positives) if epoch >= 3 else None
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group['lr'] = base_lr * lr_factor(updates, steps, config)
                optimizer.zero_grad(set_to_none=True)
                loss = model(tr.video_batch(videos, 'cuda'), tr.query_batch(queries, 'cuda'),
                             torch.as_tensor(positives, device='cuda'),
                             aux_factor=auxiliary_factor(epoch, step, steps), hard_active=epoch >= 3,
                             ambiguity=flags)
                gradient = update(model, optimizer, loss)
                updates += 1
                exposure += len(queries)
                shown += len(queries)
                seen.extend(videos.tolist())
                losses.append(float(loss.detach()))
                if step == 1 or step % 25 == 0:
                    event(output / 'events.jsonl', event='train', epoch=epoch, step=step,
                          updates=updates, loss=losses[-1], gradient=gradient, components=model.last_losses)
            expected = np.random.RandomState(config['seed'] + (epoch - 1) * 1009).permutation(len(tr.videos))[:steps * 128]
            if sorted(seen) != sorted(expected.tolist()) or len(set(seen)) != len(seen):
                raise RuntimeError('Video-balanced batch sampler coverage mismatch.')
            validation = evaluate_exact(model, va)
            if best is None or validation['sum_hits'] > best['hits']:
                best = dict(hits=validation['sum_hits'], epoch=epoch, metrics=validation['metrics'])
                best_state = cpu_state(model)
                atomic_json(output / 'best_validation.json', validation)
                atomic_checkpoint(output / 'best.pt', dict(model=best_state, config=config, epoch=epoch,
                                                          data_fingerprint=tr.fingerprint))
            elif resume and not (output / 'best.pt').exists():
                atomic_checkpoint(output / 'best.pt', dict(model=best_state, config=config, epoch=best['epoch'],
                                                          data_fingerprint=tr.fingerprint))
            event(output / 'history.jsonl', event='epoch', epoch=epoch, loss=float(np.mean(losses)),
                  metrics=validation['metrics'], best_epoch=best['epoch'], updates=updates,
                  caption_presentations=shown, epoch_seconds=time.perf_counter() - epoch_start)
            # Save all state required for an exact epoch-boundary continuation.
            atomic_checkpoint(output / 'last.pt', dict(
                model=cpu_state(model), optimizer=optimizer.state_dict(), config=config,
                data_fingerprint=tr.fingerprint, epoch=epoch, best=best, best_state=best_state,
                graph=graph, updates=updates, exposure=exposure, rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                python_rng=random.getstate()))
            if epoch - best['epoch'] >= config['patience']:
                break
            if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < config['max_epochs']:
                status = 'paused'
                break
        atomic_json(output / 'summary.json', dict(status=status, config=config, best=best,
                    completed_epochs=epoch, updates=updates, elapsed_seconds=time.perf_counter() - started,
                    peak_memory_bytes=torch.cuda.max_memory_allocated(),
                    parameters=sum(p.numel() for p in model.parameters())))
        print(f'{status}: best checkpoint {output / "best.pt"}', flush=True)
    finally:
        tr.close()
        va.close()
