import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import torch
from prefer.data import Store
from prefer.model import PreFeR
from prefer.evaluation import evaluate_accelerated, evaluate_exact
from prefer.utils import atomic_json, seed_all


def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained checkpoint.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--backend', choices=('coarse25', 'exact'), default='coarse25')
    parser.add_argument('--output', help='Evaluation JSON path; defaults to the checkpoint directory.')
    parser.add_argument('--cache-dir', help='Persistent gallery caches; defaults to the checkpoint directory/cache.')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Evaluation requires an NVIDIA GPU and CUDA PyTorch.')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = saved['config']
    seed_all(config['seed'])
    model = PreFeR(config).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    store = Store(args.data_root, config['dataset'], 'evaluation')
    try:
        cache_dir = args.cache_dir or Path(args.checkpoint).parent / 'cache'
        result = (evaluate_exact(model, store) if args.backend == 'exact'
                  else evaluate_accelerated(model, store, cache_dir))
        output = Path(args.output) if args.output else Path(args.checkpoint).parent / 'evaluation.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, result)
        print(json.dumps(result['metrics'], indent=2))
        print(f'Saved {output}', flush=True)
    finally:
        store.close()


if __name__ == '__main__':
    main()
