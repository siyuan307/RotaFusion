import csv
import json

import numpy as np

import pytest
import torch
from PIL import Image

import train
from rotafusion import RotaFusion, complexity, load_checkpoint
from rotafusion.data import ROOT
from rotafusion.model import RegionalFusion, pack_bands, spatial_update, unpack_bands


def regional():
    torch.manual_seed(3407)
    return RotaFusion()


def test_zero_coupling_exactly_matches_seeded_independent_and_learns_from_output():
    torch.manual_seed(3407)
    independent = RotaFusion('independent')
    model = regional()
    v, i = torch.rand(2, 4, 1, 31, 47)
    y = model(v, i)
    assert torch.equal(y, independent(v, i))
    assert torch.equal(model(v, v), v)
    loss = (y - torch.maximum(v, i)).abs().mean()
    loss.backward()
    weight = model.fusion.coupling.weight
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    with torch.no_grad():
        weight.sub_(.05 * weight.grad.sign())
        assert not torch.equal(y, model(v, i))
        assert torch.equal(model(v, v), v)
        torch.testing.assert_close(model(v[:1], i[:1]), model(v, i)[:1], rtol=1e-5, atol=2e-6)


def test_regional_evidence_sees_saturation_and_both_structures_without_remote_leakage():
    f = regional().fusion
    src = torch.full((2, 1, 32, 36), .5)
    with torch.no_grad():
        f.coupling.weight.fill_(.1)
        flat = f.regional_tangent(src)
        assert flat.shape == (1, 1, 8, 9) and not flat.count_nonzero()
        levels = (torch.arange(256) / 255).view(-1, 1, 1, 1).expand(-1, 1, 16, 16)
        assert not f.regional_tangent(torch.cat((levels, levels.flip(0)))).count_nonzero()
        for modality in (0, 1):
            edge = src.clone()
            edge[modality, :, 11:14, 10:14] = .9
            angle = f.regional_tangent(edge)
            assert 0 < angle[..., 3, 3].abs().item() < 1
            assert torch.equal(angle[..., 6:, :], flat[..., 6:, :])
        edge = src.clone()
        edge[1, :, 9:11, 9:11] = .95
        good = f.regional_tangent(edge)
        edge[0].zero_()
        assert not torch.equal(good, f.regional_tangent(edge))


def test_cross_frequency_operator_at_45_degrees_has_known_transfer_and_cancellation():
    f = regional().fusion
    delta = torch.zeros(1, 128, 1, 1)
    delta[:, 0] = 1
    axes = torch.zeros(1, 2, 128, 1, 1)
    axes[:, :, (0, 64)] = 1
    gain = torch.ones_like(delta)
    gain[:, 64:] = -1
    tangent = torch.ones(1, 1, 1, 1)
    expected = torch.zeros_like(delta)
    expected[:, 64] = -1
    assert torch.equal(f.coupled_mix(delta, axes, gain, tangent), expected)
    assert torch.equal(f.coupled_mix(expected, axes, gain, tangent), delta)
    gain.fill_(.5)
    assert torch.equal(f.coupled_mix(delta, axes, gain, tangent), .5 * delta)
    torch.manual_seed(44)
    axes = torch.randn(4, 2, 128, 4, 3)
    delta = torch.randn(4, 128, 4, 3)
    gain = torch.randn_like(delta).tanh()
    tangent = torch.randn(4, 1, 4, 3).tanh()
    mixed = f.coupled_mix(delta, axes, gain, tangent)
    assert torch.all(mixed.norm(dim=1) <= delta.norm(dim=1) + 1e-5)


def test_folded_regional_inference_preserves_outputs_and_budget():
    model = regional().eval()
    with torch.no_grad():
        model.fusion.coupling.weight.uniform_(-.35, .35)
        model.readout[-1].weight[16:].normal_(0, .01)
        v, i = torch.rand(2, 4, 1, 33, 51)
        folded = model.to_deploy()
        torch.testing.assert_close(folded(v, i), model(v, i), rtol=1e-5, atol=2e-6)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            assert torch.isfinite(model(v, i)).all()
    train = complexity(model)
    deploy = complexity(folded)
    assert deploy['parameters'] == 224870
    assert deploy['conv_mac'] == 3755904000
    assert 0 < deploy['parameters'] < train['parameters'] < 400_000
    assert deploy['conv_mac'] < 1.01 * complexity(RotaFusion('independent').to_deploy())['conv_mac']


@pytest.mark.parametrize('name,train_size,test_size,updates', [
    ('msrs', 1083, 361, 20400), ('m3fd', 240, 60, 4500), ('roadscene', 176, 45, 3300),
])
def test_rotafusion_cpu_check_uses_real_split_and_recipe(name, train_size, test_size, updates, capsys):
    folder = {'msrs': 'MSRS', 'm3fd': 'M3FD_Fusion_640x512', 'roadscene': 'RoadScene'}[name]
    if not (ROOT / 'data_raw' / folder).is_dir():
        pytest.skip(f'Local dataset not installed: {folder}')
    train.main(['--dataset', name, '--check'])
    log = capsys.readouterr().out
    assert f'train={train_size}, test={test_size}' in log
    assert f'updates={updates}' in log and 'CHECK OK' in log
    cfg = train.config()
    assert (cfg.batch, cfg.accum_steps, cfg.epochs, cfg.crop, cfg.seed) == (16, 1, 300, 128, 3407)
    assert (cfg.optimizer, cfg.align_every, cfg.eval_every, cfg.lr) == ('uga', 8, 5, 1e-4)
    assert isinstance(train.build_model(cfg).fusion, RegionalFusion)


def test_rotafusion_training_updates_coupling_saves_best_and_exports_images(tmp_path):
    from dataclasses import replace
    rng = np.random.default_rng(77)
    rows = []
    for index in range(17):
        row = {'id': str(index)}
        for key, shape in [('ir', (48, 48)), ('vi', (48, 48, 3))]:
            path = tmp_path / f'{index}_{key}.png'
            Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(path)
            row[key] = str(path)
        rows.append(row)
    manifest = tmp_path / 'train.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:16])
    cfg = replace(train.config(), epochs=1, crop=32)
    out = tmp_path / 'rotafusion_run'
    device = torch.device('cpu')
    train.train('msrs', cfg, manifest, rows[16:], out, device)
    net, saved = load_checkpoint(out / 'best.pt', device)
    assert saved['config']['architecture'] == 'RotaFusion' and saved['selection'] == 'best-on-test'
    assert net.fusion.coupling.weight.count_nonzero() > 0
    last = torch.load(out / 'last.pt', weights_only=True, map_location='cpu')
    assert last['optimizer']['update_alignment']['completed_steps'] == 1
    assert last['best']['mean_Qabf'] == saved['mean_Qabf']
    result = json.loads((out / 'result.json').read_text())
    assert result['dataset'] == 'msrs' and result['best'] == last['best']
    assert (out / 'assessment' / 'summary.csv').is_file()
    for folder, mode in [('RGB', 'RGB'), ('Y', 'L')]:
        with Image.open(out / 'assessment' / folder / '16.png') as image:
            assert image.mode == mode and image.size == (48, 48)
    with pytest.raises(FileExistsError):
        train.train('msrs', cfg, manifest, rows[16:], out, device)


def test_haar_preserves_fine_lines_all_phases_and_dc():
    x = torch.zeros(5, 1, 20, 28)
    for phase in range(4):
        x[phase, :, :, 8+phase] = 1
        x[phase, :, 12+phase, :] = 1
    x[4].fill_(.75)
    bands = pack_bands(x)
    assert bands.shape == (5, 16, 5, 7)
    assert torch.equal(bands[:, :1], torch.nn.functional.avg_pool2d(x, 4))
    assert not torch.count_nonzero(bands[4, 1:])
    assert torch.equal(unpack_bands(bands), x)
    z = torch.randn_like(x)
    torch.testing.assert_close(unpack_bands(pack_bands(z)), z, atol=1e-6, rtol=0)


def test_cross_block_readout_breaks_dc_constraint_without_inventing_flat_texture():
    x = torch.zeros(1, 1, 16, 24)
    x[..., 12:] = 1
    v, i = .2+.6*x, .8-.6*x
    base = .5*(i+v)
    logits = torch.zeros(1, 2, 4, 6)
    assert torch.equal(spatial_update(base, v, i, logits), base)
    logits[:, 0] = 2.
    y = spatial_update(base, v, i, logits)
    assert y[..., 12].mean() > y[..., 11].mean()
    assert torch.equal(y[..., :8], base[..., :8])
    flat = torch.full_like(x, .25)
    torch.testing.assert_close(spatial_update(base, flat, 3*flat, logits), base)
    # All three means in the straddling block coincide; the overlapping residual can move it.
    v = torch.full_like(x, .5)
    i = v.clone()
    i[..., 11] = .25
    i[..., 10] = .75
    logits[:, 0] = 0.
    logits[:, 1] = 2.
    out = spatial_update(v, v, i, logits)
    assert out[..., 8:12].mean().item() != pytest.approx(.5, abs=1e-5)
