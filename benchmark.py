"""Profile the folded RotaFusion model; add --checkpoint to time FP32 CUDA inference."""
import argparse
from pathlib import Path
import time

import torch

from rotafusion import RotaFusion, complexity, load_checkpoint


def bench_shape(model, height, width, warmup, repeats):
    gen = torch.Generator(device="cuda:0"); gen.manual_seed(3407)
    v = torch.rand(1, 1, height, width, device="cuda:0", dtype=torch.float32, generator=gen)
    i = torch.rand_like(v)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            out = model(v, i)
        torch.cuda.synchronize()
        wall, ev = [], []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start.record()
            out = model(v, i)
            end.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if out.shape != v.shape or not torch.isfinite(out).all():
                raise FloatingPointError("invalid forward during timing")
            wall.append((t1 - t0) * 1000.0)
            ev.append(start.elapsed_time(end))
    wall.sort(); ev.sort()
    return {"median_wall_ms": wall[len(wall)//2], "median_cuda_ms": ev[len(ev)//2],
            "min_wall_ms": wall[0], "max_wall_ms": wall[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=50)
    args = parser.parse_args()
    if min(args.height, args.width, args.repeats) <= 0 or args.warmup < 0:
        parser.error('Require positive dimensions/repeats and nonnegative warmup')
    if args.checkpoint:
        model, _ = load_checkpoint(args.checkpoint, 'cpu', deploy=True)
    else:
        model = RotaFusion().to_deploy()
    counts = complexity(model, height=args.height, width=args.width)
    print('RotaFusion', counts, 'conv_GFLOPs:', 2 * counts['conv_mac'] / 1e9)
    if args.checkpoint:
        if not torch.cuda.is_available():
            parser.error('Timing requires CUDA; omit --checkpoint for CPU complexity counts')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        times = bench_shape(model.to('cuda:0'), args.height, args.width, args.warmup, args.repeats)
        print(times, 'FPS:', 1000 / times['median_wall_ms'])


if __name__ == '__main__':
    main()
