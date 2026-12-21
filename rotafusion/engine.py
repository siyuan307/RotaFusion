import csv
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from statistics import fmean
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import EpochBatchSampler, PairedCropDataset, quantize, reconstruct_rgb
from .fast_uga import UpdateAlignedAdam
from .metrics import _qabf, quality
from .model import MODES, RotaFusion, load_checkpoint


@dataclass(frozen=True)
class Config:
    mode: str = 'regional'
    epochs: int = 300
    batch: int = 16
    accum_steps: int = 1
    crop: int = 128
    seed: int = 3407
    lr: float = 1e-4
    eval_every: int = 5
    align_every: int = 8
    architecture: str = 'RotaFusion'
    source_guidance: bool = True
    spatial: bool = True
    optimizer: str = 'uga'

    def __post_init__(self):
        if self.architecture != 'RotaFusion' or self.mode not in MODES:
            raise ValueError(f'Unsupported architecture/mode: {self.architecture}/{self.mode}')
        if self.mode == 'regional' and not self.source_guidance:
            raise ValueError('Regional rotation requires source guidance')
        if self.optimizer not in ('uga', 'adam'):
            raise ValueError(f'Unknown optimizer: {self.optimizer}')
        if self.batch < 4 or self.crop < 16 or min(self.epochs, self.accum_steps, self.eval_every, self.align_every) < 1:
            raise ValueError('Require batch >= 4, crop >= 16 and positive training intervals')
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError('Invalid learning rate')


def build_model(cfg):
    return RotaFusion(cfg.mode, source_guidance=cfg.source_guidance, spatial=cfg.spatial)


def make_optimizer(model, cfg):
    if cfg.optimizer == 'adam':
        return torch.optim.Adam(model.parameters(), lr=cfg.lr)
    return UpdateAlignedAdam(model.parameters(), lr=cfg.lr, align_every=cfg.align_every)


def save_checkpoint(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(data, temporary)
    os.replace(temporary, path)


def gradient(value):
    kernel = value.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).reshape(1, 1, 3, 3)
    padded = F.pad(value, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(padded, kernel).abs() + F.conv2d(padded, kernel.transpose(-2, -1)).abs()


def loss_terms(output, visible, infrared):
    y, v, i = output.float(), visible.float(), infrared.float()
    intensity = (y - torch.maximum(v, i)).abs()
    edge = (gradient(y) - torch.maximum(gradient(v), gradient(i))).abs()
    return intensity.mean(), edge.mean()


def update_batches(size, cfg, epoch):
    capacity = cfg.batch * cfg.accum_steps
    # Keep the seeded order but undo the sampler's merge of tails shorter than four.
    sampler = EpochBatchSampler(size, capacity, cfg.seed, epoch)
    order = [item for group in sampler for item in group]
    return [order[start:start+capacity] for start in range(0, size, capacity)]


def train_update(model, opt, ir, vi, device, micro_batch, phase_callback=None, *, edge_weight=.5):
    opt.zero_grad(set_to_none=True)
    if phase_callback:
        phase_callback('zero_grad')
    means = torch.zeros(2, device=device)
    for start in range(0, len(ir), micro_batch):
        chunk = slice(start, start + micro_batch)
        i, v = ir[chunk].to(device), vi[chunk].to(device)
        if phase_callback:
            phase_callback('input')
        v = (v*255).round()/255
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            output = model(v, i)
        if phase_callback:
            phase_callback('forward')
        intensity, edge = loss_terms(output, v, i)
        if phase_callback:
            phase_callback('loss')
        weight = len(i) / len(ir)
        if isinstance(opt, UpdateAlignedAdam):
            opt.backward(intensity * weight, edge * (edge_weight * weight), accumulate=start != 0)
        else:
            ((intensity + edge_weight * edge) * weight).backward()
        if phase_callback:
            phase_callback('backward')
        means += torch.stack((intensity.detach(), edge.detach())) * weight
        del output, intensity, edge
    if not torch.isfinite(means).all():
        raise FloatingPointError('Non-finite loss before optimizer update')
    if not isinstance(opt, UpdateAlignedAdam):
        nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
    opt.step()
    if isinstance(opt, UpdateAlignedAdam) and opt.last_alignment['fallback_groups']:
        raise FloatingPointError(f'Fast-UGA projection fallback at step {opt.completed_steps}')
    if phase_callback:
        phase_callback('optimizer')
    return means


def should_score(epoch, epochs, interval):
    return epoch == epochs or epoch % interval == 0


def write_table(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def consider_best(out, model, cfg, ids, epoch, step, scores, best):
    if not ids or len(ids) != len(scores) or set(ids) != set(scores):
        raise ValueError('Incomplete or mismatched test IDs')
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Non-finite test Qabf')
    current = fmean(scores[i] for i in ids)
    if best is not None and current <= best['mean_Qabf']:
        return best
    best = dict(epoch=epoch, mean_Qabf=current)
    save_checkpoint(out/'best.pt', dict(**best, step=step, config=asdict(cfg), model=model.state_dict(),
                                         selection='best-on-test', per_image=scores))
    return best


@torch.inference_mode()
def fuse_pair(model, ir_path, vi_path, device):
    with Image.open(vi_path) as image:
        visible = image.convert('RGB')
    with Image.open(ir_path) as image:
        ir = np.array(image.convert('L'))
    vi = cv2.cvtColor(np.asarray(visible), cv2.COLOR_RGB2GRAY)
    v, i = (torch.as_tensor(x, device=device, dtype=torch.float32)[None, None] / 255 for x in (vi, ir))
    y = model(v, i)
    if y.shape != i.shape or not torch.isfinite(y).all():
        raise FloatingPointError(f'Invalid prediction: {ir_path}, {vi_path}')
    return quantize(y), visible, ir


@torch.inference_mode()
def score(model, rows, device, assessment=None, *, desc=None, full_metrics=False):
    model.eval()
    if assessment is not None:
        for folder in ('Y', 'RGB'):
            (assessment/folder).mkdir(parents=True)
    scores, records = {}, []
    label = desc or ('Export best' if assessment is not None else 'Eval Qabf')
    progress = tqdm(rows, desc=label, unit='pair', file=sys.stdout, ascii=True, dynamic_ncols=True)
    running_qabf = 0.0
    for n, row in enumerate(progress, 1):
        ident = row['id']
        y8, visible, ir = fuse_pair(model, row['ir'], row['vi'], device)
        # The reference metrics round visible luminance separately from the OpenCV model input.
        v_float = np.asarray(visible, dtype=np.float32) / 255
        vis8 = np.rint((.299*v_float[..., 0] + .587*v_float[..., 1] + .114*v_float[..., 2])*255).astype(np.uint8)
        if assessment is None and not full_metrics:
            scores[ident] = _qabf(ir, vis8, y8)
        else:
            metrics = quality(ir, vis8, y8)
            scores[ident] = metrics['Qabf']
            records.append(dict(id=ident, **metrics))
        if assessment is not None:
            gray = Image.fromarray(y8)
            gray.save(assessment/'Y'/f'{ident}.png')
            reconstruct_rgb(gray, visible).save(assessment/'RGB'/f'{ident}.png')
        running_qabf += scores[ident]
        progress.set_postfix_str(f'Qabf={running_qabf/n:.5f}', refresh=False)
    if assessment is not None:
        write_table(assessment/'per_image.csv', records)
        write_table(assessment/'summary.csv', [{k:fmean(r[k] for r in records) for k in metrics}])
    return records if full_metrics else scores


def fit(cfg, train_manifest, test_rows, out, device, *, memory_probe_updates=0):
    data = PairedCropDataset(train_manifest, cfg.crop, cfg.seed)
    ids = [r['id'] for r in test_rows]
    if not ids or len(set(ids)) != len(ids) or set(ids).intersection(r['id'] for r in data.rows):
        raise ValueError('Expected unique test IDs disjoint from training')
    if memory_probe_updates and device.type != 'cuda':
        raise ValueError('Memory probes require CUDA')
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    opt = make_optimizer(model, cfg)
    aligned_optimizer = isinstance(opt, UpdateAlignedAdam)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs, eta_min=1e-6)
    best = None
    step = 0
    def record_memory(phase):
        if not memory_probe_updates or step >= memory_probe_updates:
            return
        torch.cuda.synchronize(device)
        row = dict(update=step + 1, phase=phase,
                   allocated_bytes=torch.cuda.memory_allocated(device),
                   reserved_bytes=torch.cuda.memory_reserved(device),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (out/'memory_probe.csv').open('a', encoding='utf-8', newline='') as memory_file:
            log = csv.DictWriter(memory_file, fieldnames=row)
            log.writerow(row)
            memory_file.flush()
        torch.cuda.reset_peak_memory_stats(device)

    print(f'{out} | {cfg} | {device} | train={len(data)} test={len(ids)}', flush=True)
    if memory_probe_updates:
        with (out/'memory_probe.csv').open('x', encoding='utf-8', newline='') as memory_file:
            csv.writer(memory_file).writerow(['update', 'phase', 'allocated_bytes', 'reserved_bytes',
                                              'peak_allocated_bytes', 'peak_reserved_bytes'])
    with (out/'training.csv').open('x', encoding='utf-8', newline='') as f:
        log = csv.writer(f)
        log.writerow(['epoch', 'step', 'lr', 'intensity', 'edge', 'checks', 'projections', 'mean_Qabf', 'best_epoch'])
        for epoch in range(1, cfg.epochs+1):
            model.train()
            groups = update_batches(len(data), cfg, epoch-1)
            loader = DataLoader(data, batch_sampler=groups, num_workers=0)
            totals = torch.zeros(2, device=device)
            checks = projections = 0
            lr = opt.param_groups[0]['lr']
            progress = tqdm(loader, desc=f'RotaFusion {epoch}/{cfg.epochs}', unit='update', file=sys.stdout,
                            ascii=True, dynamic_ncols=True)
            for ir, vi in progress:
                probe_this_update = bool(memory_probe_updates and step < memory_probe_updates)
                if probe_this_update:
                    torch.cuda.reset_peak_memory_stats(device)
                    record_memory('before_update')
                means = train_update(model, opt, ir, vi, device, cfg.batch,
                                     phase_callback=record_memory if probe_this_update else None)
                step += 1
                totals += means * len(ir)
                if aligned_optimizer:
                    checks += int(opt.last_alignment['alignment_checked'])
                    projections += opt.last_alignment['projected_groups']
                loss = (means[0] + .5*means[1]).item()
                suffix = f' UGA={projections}/{checks}' if aligned_optimizer else ''
                progress.set_postfix_str(f'loss={loss:.4f}{suffix}', refresh=False)
            scheduler.step()
            current = None
            if should_score(epoch, cfg.epochs, cfg.eval_every):
                scores = score(model, test_rows, device, desc=f'Eval {epoch}/{cfg.epochs}')
                best = consider_best(out, model, cfg, ids, epoch, step, scores, best)
                current = fmean(scores.values())
            save_checkpoint(out/'last.pt', dict(config=asdict(cfg), epoch=epoch, step=step, model=model.state_dict(),
                                                optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), best=best))
            log.writerow([epoch, step, lr, *(totals/len(data)).tolist(), checks, projections, current,
                          best['epoch'] if best else None])
            f.flush()
            print(f'epoch={epoch} step={step} Qabf={current} best={best}', flush=True)
    if memory_probe_updates and step < memory_probe_updates:
        raise RuntimeError(f'Memory probe ended after {step} updates; expected {memory_probe_updates}')
    winner, saved = load_checkpoint(out/'best.pt', device)
    replay = score(winner, test_rows, device, out/'assessment', desc=f"Export best epoch {saved['epoch']}")
    if any(not math.isclose(replay[i], saved['per_image'][i], abs_tol=1e-6, rel_tol=0) for i in ids):
        raise ValueError('Best checkpoint failed per-image reproduction')
    print(f'Best verified: {out / "best.pt"} {best}', flush=True)
    return best
