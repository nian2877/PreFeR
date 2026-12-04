"""Prepare one dataset's downloaded feature package."""
import argparse
from prefer.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('activitynet', 'charades', 'tvr', 'qvhighlights'))
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--source-dir', help='Optional location of an already extracted feature package.')
    args = parser.parse_args()
    prepare(args.dataset, args.data_root, args.source_dir)


if __name__ == '__main__':
    main()
