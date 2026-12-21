"""Fuse a registered pair or evaluate RotaFusion on a test split or CSV manifest."""
import argparse
from pathlib import Path
from statistics import fmean

import cv2
from PIL import Image
import torch

from rotafusion import load_checkpoint
from rotafusion.data import SPLITS, read_rows, read_split, reconstruct_rgb
from rotafusion.engine import fuse_pair, score
from rotafusion.metrics import QUALITY


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Training checkpoint (best.pt or last.pt)')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--dataset', choices=SPLITS, help='Evaluate only the named test split')
    source.add_argument('--manifest', type=Path, help='CSV: id,ir,vi; paths relative to the CSV')
    source.add_argument('--ir', type=Path, help='Infrared image, paired with --vi')
    parser.add_argument('--vi', type=Path, help='Visible image, paired with --ir')
    parser.add_argument('--output', type=Path, required=True, help='New directory for Y, RGB and batch metrics')
    parser.add_argument('--deploy', action='store_true', help='Fold directional convolutions before inference')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    if (args.ir is None) != (args.vi is None):
        parser.error('Provide both --ir and --vi for a single pair')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model, _ = load_checkpoint(args.checkpoint, device, deploy=args.deploy)
    if args.ir:
        y, visible, _ = fuse_pair(model, args.ir, args.vi, device)
        gray = Image.fromarray(y)
        args.output.mkdir(parents=True, exist_ok=False)
        gray.save(args.output / 'Y.png')
        reconstruct_rgb(gray, visible).save(args.output / 'RGB.png')
    else:
        rows = read_split(SPLITS[args.dataset][1]) if args.dataset else read_rows(args.manifest)
        args.output.mkdir(parents=True, exist_ok=False)
        results = score(model, rows, device, args.output, desc='RotaFusion', full_metrics=True)
        print({key: fmean(row[key] for row in results) for key in QUALITY})
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
