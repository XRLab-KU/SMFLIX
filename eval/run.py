"""Run eval.infer and then eval.test with the same arguments.

Usage (from the repo root):
    python -m eval.run --data_root /path/to/SMFLIX-Set
"""
import argparse
import subprocess
import sys

DATASETS = ['ubody', 'motionx', 'talkshow', 'signavatar']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True, help='SMFLIX-Set folder')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--out_dir', default='outputs/eval')
    args = parser.parse_args()

    common = ['--data_root', args.data_root, '--datasets', *args.datasets]
    steps = [['eval.infer', *common, '--out_dir', args.out_dir],
             ['eval.test',  *common, '--pred_dir', args.out_dir, '--output_dir', args.out_dir]]
    for step in steps:
        print(f'[run] python -m {" ".join(step)}', flush=True)
        subprocess.run([sys.executable, '-m', *step], check=True)


if __name__ == '__main__':
    main()
