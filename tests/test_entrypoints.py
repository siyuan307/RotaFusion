from dataclasses import asdict

import numpy as np
from PIL import Image
import pytest
import torch

import inference
from prepare_m3fd import resize_pair
from rotafusion import RotaFusion
from rotafusion.data import read_rows
from rotafusion.engine import Config, score


def test_inference_matches_assessment_and_respects_existing_files(tmp_path):
    model = RotaFusion().eval()
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model': model.state_dict(), 'config': asdict(Config())}, checkpoint)
    rng = np.random.default_rng(17)
    ir, vi = tmp_path / 'ir.png', tmp_path / 'vi.png'
    for path, shape in [(ir, (31, 37)), (vi, (31, 37, 3))]:
        Image.fromarray(rng.integers(0, 256, shape, dtype='uint8')).save(path)
    args = ['--checkpoint', str(checkpoint), '--device', 'cpu']
    out = tmp_path / 'single'
    pair_args = args + ['--ir', str(ir), '--vi', str(vi), '--output', str(out)]
    inference.main(pair_args)
    manifest = tmp_path / 'pairs.csv'
    manifest.write_text('id,ir,vi\npair,ir.png,vi.png\n', encoding='utf-8')
    batch = tmp_path / 'batch'
    inference.main(args + ['--manifest', str(manifest), '--output', str(batch)])
    expected = tmp_path / 'expected'
    score(model, read_rows(manifest), torch.device('cpu'), expected)
    for name in ('Y', 'RGB'):
        ref = (expected / name / 'pair.png').read_bytes()
        assert (out / f'{name}.png').read_bytes() == ref
        assert (batch / name / 'pair.png').read_bytes() == ref
    for name in ('per_image.csv', 'summary.csv'):
        assert (batch / name).read_bytes() == (expected / name).read_bytes()
    with pytest.raises(FileExistsError):
        inference.main(pair_args)
    with pytest.raises(SystemExit):
        inference.main(args + ['--ir', str(ir), '--output', str(tmp_path / 'bad')])


def test_equal_flat_pair_without_metrics(tmp_path):
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model': RotaFusion().state_dict(), 'config': asdict(Config())}, checkpoint)
    p = tmp_path / 'flat.png'
    Image.new('L', (9, 11), 88).save(p)
    out = tmp_path / 'result'
    inference.main(['--checkpoint', str(checkpoint), '--device', 'cpu', '--deploy',
                    '--ir', str(p), '--vi', str(p), '--output', str(out)])
    with Image.open(out / 'Y.png') as y:
        assert y.size == (9, 11) and y.getextrema() == (88, 88)


def test_prepare_m3fd_preserves_channels_and_matches_lanczos(tmp_path):
    src, out = tmp_path / 'source', tmp_path / 'prepared'
    for key in ('Ir', 'Vis'):
        (src / key).mkdir(parents=True)
        (out / key).mkdir(parents=True)
        pixels = np.random.default_rng(47).integers(0, 256, (80, 124, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(src / key / '00000.png')
    resize_pair(src, out, '00000.png')
    for key in ('Ir', 'Vis'):
        with Image.open(src / key / '00000.png') as x, Image.open(out / key / '00000.png') as y:
            assert y.size == (640, 512) and y.mode == x.mode
            np.testing.assert_array_equal(y, x.resize((640, 512), Image.Resampling.LANCZOS))
