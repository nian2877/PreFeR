"""Train PreFeR on a prepared feature dataset."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from prefer.config import load_config
from prefer.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', help='Path to last.pt for epoch-boundary continuation.')
    parser.add_argument('--stop-after-epoch', type=int, help='Pause after this epoch without changing the learning-rate schedule.')
    args = parser.parse_args()
    train(load_config(args.config, args.seed), args.data_root, args.output_dir, args.resume, args.stop_after_epoch)


if __name__ == '__main__':
    main()
