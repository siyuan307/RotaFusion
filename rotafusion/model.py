import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

MODES = ('regional', 'independent', 'joint', 'high', 'sum', 'fixed', 'none')


def reflect(value, vector):
    return value - 2 * vector * (value * vector).sum(dim=1, keepdim=True)


def apply_operator(difference, vectors, eigenvalues):
    first, second = vectors[:, 0], vectors[:, 1]
    value = reflect(reflect(difference, first), second)
    value = eigenvalues * value
    return reflect(reflect(value, second), first)


def rotate(delta, axes, gains):
    norm = torch.linalg.vector_norm(axes, dim=2, keepdim=True)
    unit = axes / norm.clamp_min(1e-8)
    fallback = axes.new_zeros(1, 1, axes.shape[2], 1, 1)
    fallback[:, :, 0] = 1
    return apply_operator(delta, torch.where(norm > 1e-8, unit, fallback), gains)


def _split(x):
    a, b, c, d = F.pixel_unshuffle(x, 2).chunk(4, dim=1)
    top, bottom = a + b, c + d
    left, right = a - b, c - d
    return torch.cat((top + bottom, left + right, top - bottom, left - right), 1) * .25


def _merge(x):
    dc, horizontal, vertical, diagonal = x.chunk(4, dim=1)
    top, bottom = dc + vertical, dc - vertical
    left, right = horizontal + diagonal, horizontal - diagonal
    return F.pixel_shuffle(torch.cat((top + left, top - left, bottom + right, bottom - right), 1), 2)


def pack_bands(x):
    fine = _split(x)
    # Keep all four spatial phases of each fine detail band instead of decimating it.
    return torch.cat((_split(fine[:, :1]), F.pixel_unshuffle(fine[:, 1:], 2)), 1)


def unpack_bands(x):
    return _merge(torch.cat((_merge(x[:, :4]), F.pixel_shuffle(x[:, 4:], 2)), 1))


class DirectionalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.square = nn.Conv2d(width, width, 3, padding=1)
        self.horizontal = nn.Conv2d(width, width, (1, 3), padding=(0, 1), bias=False)
        self.vertical = nn.Conv2d(width, width, (3, 1), padding=(1, 0), bias=False)

    def forward(self, x):
        y = self.square(x)
        if self.horizontal is not None:
            y = y + self.horizontal(x) + self.vertical(x) + x
        return F.silu(y)

    @torch.no_grad()
    def fold(self):
        if self.horizontal is None:
            return
        kernel = self.square.weight
        kernel[:, :, 1:2, :].add_(self.horizontal.weight)
        kernel[:, :, :, 1:2].add_(self.vertical.weight)
        kernel[:, :, 1, 1].diagonal().add_(1)
        self.horizontal = self.vertical = None


class SourceGuidedFusion(nn.Module):
    def __init__(self, mode, source_guidance=True):
        super().__init__()
        if mode not in MODES or mode == 'regional':
            raise ValueError(mode)
        self.mode = mode
        self.source_guidance = source_guidance
        if mode == 'sum':
            return
        self.query = nn.Conv2d(3, 16, 6, stride=4, padding=1, padding_mode='replicate')
        self.key = nn.Conv2d(128, 16, 1)
        self.axes = nn.Conv2d(32, 256, 1)
        self.gates = nn.Conv2d(256, 128, 1, groups=2)
        phase = (torch.arange(128) + .5) * (math.pi / 128)
        fixed = torch.stack((torch.ones_like(phase), phase.cos()))
        self.register_buffer('fixed_axes', fixed.view(1, 2, 128, 1, 1), persistent=False)

    def decisions(self, visible, infrared, sources):
        kv, ki = self.key(torch.cat((visible, infrared), 0)).chunk(2, 0)
        if self.source_guidance:
            contrast = sources - F.avg_pool2d(sources, 3, 1, 1, count_include_pad=False)
            raw = torch.cat((sources, contrast.relu(), (-contrast).relu()), 1)
            qv, qi = self.query(raw).tanh().chunk(2, 0)
            kv, ki = kv * (1 + qi), ki * (1 + qv)
        cross = torch.cat((kv, ki), 1)
        code = self.axes(cross)
        # Both heads remain trainable in the fixed and unrotated controls.
        gains = self.gates(F.silu(code)).float().tanh()
        return code.float().unflatten(1, (2, 128)), gains

    def mix(self, delta, axes, gains):
        if self.mode == 'none':
            return delta * gains
        if self.mode == 'fixed':
            axes = self.fixed_axes
        if self.mode in ('joint', 'fixed'):
            return rotate(delta, axes, gains)
        if self.mode == 'high':
            high = rotate(delta[:, 64:], axes[:, :, 64:], gains[:, 64:])
            return torch.cat((torch.zeros_like(high), high), 1)
        low = rotate(delta[:, :64], axes[:, :, :64], gains[:, :64])
        high = rotate(delta[:, 64:], axes[:, :, 64:], gains[:, 64:])
        return torch.cat((low, high), 1)

    def forward(self, visible, infrared, sources):
        base = visible + infrared
        if self.mode == 'sum':
            return base
        axes, gains = self.decisions(visible, infrared, sources)
        change = self.mix(infrared.float() - visible.float(), axes, gains)
        return base + change.to(base.dtype)


class RegionalFusion(SourceGuidedFusion):
    def __init__(self):
        super().__init__('independent')
        self.coupling = nn.Conv2d(4, 1, 1, bias=False)
        nn.init.zeros_(self.coupling.weight)

    def regional_tangent(self, sources):
        # Pool both moments before estimating contrast to retain sub-block edges.
        v, i = sources.float().chunk(2, 0)
        moments = F.avg_pool2d(torch.cat((v, i, v.square(), i.square()), 1), 4)
        mean, square = F.avg_pool2d(moments, 3, 1, 1, count_include_pad=False).chunk(2, 1)
        # A binary half-level floor keeps flat 8-bit regions exactly uncoupled despite FP32 cancellation.
        contrast = (square - mean.square()).clamp_min((1 / 512) ** 2).sqrt() - 1 / 512
        vis, ir = contrast.chunk(2, 1)
        total = vis + ir
        support = total / (total + 1 / 255)
        exposure = (1 - 4 * (mean[:, :1] - square[:, :1])).clamp(0, 1)
        balance = (ir - vis) / (total + 1 / 255)
        evidence = torch.cat((exposure, vis, ir, balance), 1)
        return support * self.coupling(evidence).float().tanh()

    def coupled_mix(self, delta, axes, gains, tangent):
        # R^T diag(A_low, A_high) R, with tan(theta)=t and both normalizers folded into the inverse.
        low, high = delta.chunk(2, 1)
        rotated = torch.cat((low - tangent * high, high + tangent * low), 1)
        a, b = self.mix(rotated, axes, gains).chunk(2, 1)
        return torch.cat((a + tangent * b, b - tangent * a), 1) / (1 + tangent.square())

    def forward(self, visible, infrared, sources):
        base = visible + infrared
        axes, gains = self.decisions(visible, infrared, sources)
        diff = infrared.float() - visible.float()
        change = self.coupled_mix(diff, axes, gains, self.regional_tangent(sources))
        return base + change.to(base.dtype)


def spatial_update(base, visible, infrared, logits):
    fields = torch.cat((visible, infrared, base), 1)
    hp = fields - F.avg_pool2d(fields, 5, 1, 2, count_include_pad=False)
    source, current = hp[:, :2], hp[:, 2:]
    limit = source.abs().amax(1, keepdim=True)
    residual = (source - current).clamp(-limit, limit)
    weights = F.interpolate(logits.tanh(), size=base.shape[-2:], mode='bilinear', align_corners=False)
    return base + .5 * (weights * residual).sum(1, keepdim=True)


class _HaarFusion(nn.Module):
    def encode(self, bands):
        base = self.base(bands[:, :1])
        context = F.interpolate(self.context(base), size=base.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat((base + context, self.detail(bands[:, 1:])), 1)

    def forward(self, visible, infrared):
        if visible.ndim != 4 or visible.shape != infrared.shape or visible.shape[1] != 1:
            raise ValueError('Expected paired Bx1xHxW luminance images')
        h, w = visible.shape[-2:]
        sources = torch.cat((visible, infrared), 0).float()
        if h % 4 or w % 4:
            sources = F.pad(sources, (0, -w % 4, 0, -h % 4), mode='replicate')
        bands = pack_bands(sources)
        vis_features, ir_features = self.encode(bands).chunk(2, 0)
        residual, spatial = self.predict(vis_features, ir_features, sources)
        vis, ir = bands.chunk(2, 0)
        delta = ir - vis
        # Brightness and signed detail have different evidence: compare DC values but AC magnitudes.
        a, b = vis[:, 1:].abs(), ir[:, 1:].abs()
        prior = torch.cat((3 * delta[:, :1], 2 * (b-a) / (a+b+1/255)), 1)
        correction = unpack_bands((prior + residual).tanh() * delta)
        v, i = sources.chunk(2, 0)
        y = (v + i) * .5 + .5 * correction
        if spatial is not None:
            y = spatial_update(y, v, i, spatial)
        return y[..., :h, :w].clamp(0., 1.)

    def to_deploy(self):
        net = copy.deepcopy(self).eval()
        for block in list(net.modules()):
            if isinstance(block, DirectionalBlock):
                block.fold()
        return net.requires_grad_(False)


class RotaFusion(_HaarFusion):
    def __init__(self, mode='regional', *, source_guidance=True, spatial=True):
        super().__init__()
        if mode == 'regional' and not source_guidance:
            raise ValueError('Regional rotation requires source guidance')
        self.spatial = spatial
        self.base = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(nn.AvgPool2d(2, ceil_mode=True),
                                     *(DirectionalBlock(64) for _ in range(3)), nn.Conv2d(64, 64, 1))
        self.detail = nn.Sequential(nn.Conv2d(15, 32, 3, padding=1), nn.SiLU(),
                                    DirectionalBlock(32), DirectionalBlock(32), nn.Conv2d(32, 64, 1))
        self.readout = nn.Sequential(nn.Conv2d(128, 48, 1), nn.SiLU(),
                                     DirectionalBlock(48), DirectionalBlock(48), nn.Conv2d(48, 18, 3, padding=1))
        # The extra two gates start closed, so no unconditional high-pass correction is applied.
        with torch.no_grad():
            self.readout[-1].weight[16:].zero_()
            self.readout[-1].bias[16:].zero_()
        self.fusion = RegionalFusion() if mode == 'regional' else SourceGuidedFusion(mode, source_guidance)

    def predict(self, visible, infrared, sources):
        fused = self.fusion(visible, infrared, sources)
        residual, spatial = self.readout(fused).float().split((16, 2), dim=1)
        return residual, spatial if self.spatial else None


@torch.no_grad()
def complexity(net, height=480, width=640):
    """One image pair; count convolutions only, on shape-only tensors."""
    traced = copy.deepcopy(net).to('meta').eval()
    counts = dict(parameters=sum(p.numel() for p in net.parameters()), conv_calls=0, conv_mac=0)

    def record(conv, inputs, output):
        counts['conv_calls'] += 1
        counts['conv_mac'] += output.numel() * conv.weight[0].numel()

    for layer in traced.modules():
        if isinstance(layer, nn.Conv2d):
            layer.register_forward_hook(record)
    if isinstance(traced, nn.Conv2d):
        traced(torch.empty(1, traced.in_channels, height, width, device='meta'))
    else:
        x = torch.empty(1, 1, height, width, device='meta')
        traced(x, x)
    return counts


def load_checkpoint(path, device, *, deploy=False):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    cfg = saved['config']
    model = RotaFusion(cfg['mode'], source_guidance=cfg['source_guidance'], spatial=cfg['spatial'])
    model.load_state_dict(saved['model'], strict=True)
    if deploy:
        model = model.to_deploy()
    return model.to(device).eval(), saved
