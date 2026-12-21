"""Train RotaFusion from scratch; select the highest mean test Qabf every five epochs."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json

import cv2
import torch

from rotafusion import complexity
from rotafusion.data import ROOT, PairedCropDataset, split
from rotafusion.engine import Config, build_model, fit, update_batches


def config():
    return Config()


@torch.no_grad()
def preflight(cfg, train_manifest, test_rows):
    data = PairedCropDataset(train_manifest, cfg.crop, cfg.seed)
    groups = update_batches(len(data), cfg, 0)
    ir, vi = (torch.stack(images) for images in zip(*(data[index] for index in groups[0][:4])))
    model = build_model(cfg).eval()
    y = model((vi * 255).round() / 255, ir)
    if y.shape != ir.shape or not torch.isfinite(y).all():
        raise RuntimeError('Invalid RotaFusion CPU prediction')
    print(f'CHECK OK: {cfg} updates={len(groups) * cfg.epochs} test={len(test_rows)} '
          f'train_model={complexity(model)} folded={complexity(model.to_deploy())}', flush=True)


def train(name, cfg, train_manifest, test_rows, out, device):
    best = fit(cfg, train_manifest, test_rows, out, device)
    result = dict(dataset=name, config=asdict(cfg), test_pairs=len(test_rows),
                  selection='best-on-test', best=best)
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(f'COMPLETE {name}: {best} out={out}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=('Place paired data under data_raw/ as listed in manifests/:\n'
                '  MSRS/{train,test}/{ir,vi}/\n'
                '  M3FD_Fusion_640x512/{Ir,Vis}/ (run python prepare_m3fd.py to resize)\n'
                '  RoadScene/{cropinfrared,crop_LR_visible}/\n'
                'Training requires CUDA with BF16 support. Checkpoints and assessment: runs/RotaFusion_*/'))
    parser.add_argument('--dataset', required=True, choices=('msrs', 'm3fd', 'roadscene'))
    parser.add_argument('--check', action='store_true', help='Check the split and a CPU forward pass only')
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = config()
    train_manifest, test_rows = split(args.dataset)
    preflight(cfg, train_manifest, test_rows)
    if args.check:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('RotaFusion training requires a CUDA device with BF16 support')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = ROOT / 'runs' / f'RotaFusion_{args.dataset}_{stamp}'
    train(args.dataset, cfg, train_manifest, test_rows, out, torch.device('cuda:0'))


if __name__ == '__main__':
    main()
