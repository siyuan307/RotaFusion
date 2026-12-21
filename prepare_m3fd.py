"""Resize the M3FD fusion subset directly to 640 x 512 with Lanczos resampling."""
import argparse
import csv
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from rotafusion.data import MANIFESTS, ROOT, SPLITS


def resize_pair(source, output, name):
    for folder in ('Ir', 'Vis'):
        with Image.open(source / folder / name) as image:
            image.resize((640, 512), Image.Resampling.LANCZOS).save(output / folder / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data_raw' / 'M3FD_Fusion',
                        help='Original M3FD fusion directory containing Ir/ and Vis/')
    args = parser.parse_args()
    output = ROOT / 'data_raw' / 'M3FD_Fusion_640x512'
    names = []
    for filename, _, _ in SPLITS['m3fd']:
        with (MANIFESTS / filename).open(encoding='utf-8-sig', newline='') as stream:
            names.extend(Path(row['ir']).name for row in csv.DictReader(stream))
    for name in names:
        for folder in ('Ir', 'Vis'):
            path = args.source / folder / name
            if not path.is_file():
                raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    for folder in ('Ir', 'Vis'):
        (output / folder).mkdir()
    for name in tqdm(names, desc='M3FD', unit='pair'):
        resize_pair(args.source, output, name)
    print(f'Saved {len(names)} pairs to {output}')


if __name__ == '__main__':
    main()
