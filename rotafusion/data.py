import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / 'manifests'
SPLITS = {
    'msrs': (
        ('msrs_all_train.csv', 1083, '89f545f1794500f6b83e904b80c58a0504e433ef9506c5d7ffd8ccdf4da1c42f'),
        ('msrs_test.csv', 361, '108bc365d71408bbefc2ee4b492e7446f67051a748f3749c8386f945bd1c8b5a'),
    ),
    'm3fd': (
        ('m3fd_train_conservative.csv', 240, '7c474a6dc9449cee03fec3819b4c3b91211293f65e00c39e3389e01240ba2667'),
        ('m3fd_test_conservative.csv', 60, '445cb1f2611cf9534493b9b82b274b484bff2379435b55bbbf5fd387f3ec6c45'),
    ),
    'roadscene': (
        ('roadscene_train.csv', 176, '54e29210110afe7b775ccf0a620074759a8598e30126f6548aada470e3bfda1e'),
        ('roadscene_test.csv', 45, 'f37b6cc46372f29e23506be1a2eb0013aa0e0e865ffd18b12ac1adf351c24f6d'),
    ),
}


def read_rows(manifest):
    manifest = Path(manifest).resolve()
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        result = list(csv.DictReader(stream))
    if not result or not all({'id', 'ir', 'vi'} <= row.keys() for row in result):
        raise ValueError(f'Invalid pair manifest: {manifest}')
    names = [row['id'] for row in result]
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate IDs in {manifest}')
    if any(not name or name in ('.', '..') or '/' in name or '\\' in name or ':' in name for name in names):
        raise ValueError(f'Expected plain image IDs in {manifest}')
    for row in result:
        for key in ('ir', 'vi'):
            path = Path(row[key])
            if not path.is_absolute():
                path = manifest.parent / path
            if not path.is_file():
                raise FileNotFoundError(f'{row["id"]}: missing {key}: {path}')
            row[key] = str(path.resolve())
    return result


def read_split(part):
    filename, count, digest = part
    rows = read_rows(MANIFESTS / filename)
    keys = [(r['id'], Path(r['ir']).name, Path(r['vi']).name, r.get('scene_group', '')) for r in rows]
    if len(rows) != count or hashlib.sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f'Unexpected split: {filename}')
    return rows


def split(name):
    files = SPLITS[name]
    train, test = (read_split(part) for part in files)
    if {r['id'] for r in train}.intersection(r['id'] for r in test):
        raise ValueError(f'Overlapping train/test IDs: {name}')
    if name in ('m3fd', 'roadscene') and {r['scene_group'] for r in train}.intersection(r['scene_group'] for r in test):
        raise ValueError(f'{name.upper()} scene group overlap')
    print(f'{name}: train={len(train)}, test={len(test)}, manifest={MANIFESTS/files[0][0]}', flush=True)
    return MANIFESTS / files[0][0], test


def read_luma(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).copy())[None]


def read_pair(row):
    infrared, visible = read_luma(row['ir']), read_luma(row['vi'])
    if infrared.shape != visible.shape:
        raise ValueError(f'{row["id"]}: source dimensions do not match')
    return infrared, visible


class PairedCropDataset(Dataset):
    def __init__(self, manifest, crop, seed):
        self.rows = read_rows(manifest)
        self.crop = crop
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        epoch, index = index
        row = self.rows[index]
        infrared, visible = read_pair(row)
        height, width = infrared.shape[-2:]
        if min(height, width) < self.crop:
            raise ValueError(f'{row["id"]}: image smaller than crop {self.crop}')
        token = f'{self.seed}/{epoch}/{row["id"]}'.encode('utf-8')
        rng = random.Random(int.from_bytes(hashlib.sha256(token).digest()[:8], 'big'))
        top, left = rng.randrange(height - self.crop + 1), rng.randrange(width - self.crop + 1)
        infrared = infrared[:, top:top + self.crop, left:left + self.crop]
        visible = visible[:, top:top + self.crop, left:left + self.crop]
        if rng.random() < 0.5:
            infrared, visible = infrared.flip(-1), visible.flip(-1)
        if rng.random() < 0.5:
            infrared, visible = infrared.flip(-2), visible.flip(-2)
        return infrared.contiguous(), visible.contiguous()


class EpochBatchSampler(Sampler):
    def __init__(self, size, batch_size, seed, epoch, start_batch=0):
        self.size, self.batch_size, self.seed, self.epoch, self.start_batch = size, batch_size, seed, epoch, start_batch

    def __iter__(self):
        indices = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        batches = [indices[start:start + self.batch_size] for start in range(0, self.size, self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) < 4:
            batches[-2].extend(batches.pop())
        for batch in batches[self.start_batch:]:
            yield [(self.epoch, index) for index in batch]

    def __len__(self):
        count = math.ceil(self.size / self.batch_size)
        if count > 1 and 0 < self.size % self.batch_size < 4:
            count -= 1
        return count - self.start_batch


def quantize(tensor):
    return np.rint(tensor.detach().float().cpu().numpy().squeeze().clip(0, 1) * 255).astype(np.uint8)


def reconstruct_rgb(fused_y, visible):
    if fused_y.mode != 'L' or fused_y.size != visible.size:
        raise ValueError('Fused Y must be an L image matching the visible image size')
    _, cb, cr = visible.convert('YCbCr').split()
    return Image.merge('YCbCr', (fused_y, cb, cr)).convert('RGB')
