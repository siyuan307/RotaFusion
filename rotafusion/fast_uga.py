import copy
import math

import torch


@torch.no_grad()
def project_update(proposal, gradients, metric, tolerance=1e-10):
    if (proposal.ndim != 1 or gradients.shape != (2, proposal.numel())
            or metric.shape != proposal.shape or tolerance <= 0 or not math.isfinite(tolerance)):
        raise ValueError('Expected one update vector, two gradient rows and a positive tolerance')
    u, g, diagonal = proposal.double(), gradients.double(), metric.double()
    if not bool(torch.isfinite(u).all() & torch.isfinite(g).all()
                & torch.isfinite(diagonal).all() & (diagonal > 0).all()):
        raise ValueError('Projection inputs must be finite and the metric positive')
    before = g @ u
    info = {'projected': False, 'fallback': False, 'active_constraints': 0,
            'before_dot': before.tolist(), 'after_dot': before.tolist(), 'relative_distance': 0.}
    if bool((before >= 0).all()):
        return proposal, info
    root_metric = diagonal.sqrt()
    whitened = g / root_metric
    norms = whitened.norm(dim=1)
    normals = whitened / torch.where(norms > 0, norms, torch.ones_like(norms))[:, None]
    z = root_metric * u
    effective_tolerance = max(tolerance, 16 * torch.finfo(proposal.dtype).eps)

    def feasible(value):
        scale = (g.abs() * torch.maximum(value.abs(), u.abs())).sum(dim=1).clamp_min(torch.finfo(torch.float64).tiny)
        return bool(((g @ value) >= -effective_tolerance * scale).all())

    candidates = []
    for index in range(2):
        if float(norms[index]) > 0:
            normal = normals[index]
            amount = torch.dot(normal, z)
            if float(amount) < 0:
                candidates.append((z - amount * normal, 1))
    if bool((norms > 0).all()):
        original = g / g.norm(dim=1)[:, None]
        independent = (original[1] - torch.dot(original[0], original[1]) * original[0]).norm()
        first = normals[0]
        cosine = torch.dot(first, normals[1])
        residual = normals[1] - cosine * first
        residual = residual - torch.dot(first, residual) * first
        length = residual.norm()
        if float(independent) > 32 * torch.finfo(torch.float64).eps and float(length) > 0:
            second = residual / length
            a, b = torch.dot(first, z), torch.dot(second, z)
            multiplier_second = -b / length
            multiplier_first = -a - cosine * multiplier_second
            multipliers = torch.stack((multiplier_first, multiplier_second))
            if bool((multipliers >= -tolerance * multipliers.abs().amax().clamp_min(1)).all()):
                candidate = z - a * first - b * second
                candidate = candidate - torch.dot(first, candidate) * first - torch.dot(second, candidate) * second
                candidates.append((candidate, 2))
    best, distance, active_count = None, float('inf'), 0
    for candidate_z, count in candidates:
        candidate = (candidate_z / root_metric).to(proposal.dtype).double()
        if not bool(torch.isfinite(candidate).all()) or not feasible(candidate):
            continue
        score = float(((candidate - u).square() * diagonal).sum())
        if score < distance:
            best, distance, active_count = candidate, score, count
    if best is None:
        best = torch.zeros_like(u)
        info['fallback'] = True
        distance = float((u.square() * diagonal).sum())
    result = best.to(proposal.dtype)
    energy = float((u.square() * diagonal).sum())
    info.update({'projected': True, 'active_constraints': active_count,
                 'after_dot': (g @ result.double()).tolist(),
                 'relative_distance': math.sqrt(distance / energy) if energy > 0 else 0.,
                 'effective_tolerance': effective_tolerance})
    return result, info


class UpdateAlignedAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-4, betas=(.9, .999), eps=1e-8, *,
                 mode='uga', align_every=8, projection_tol=1e-10):
        if mode not in ('uga', 'split_sum'):
            raise ValueError('Update mode must be uga or split_sum')
        if isinstance(align_every, bool) or not isinstance(align_every, int) or align_every < 1:
            raise ValueError('align_every must be a positive integer')
        if not math.isfinite(projection_tol) or projection_tol <= 0:
            raise ValueError('projection_tol must be finite and positive')
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.alignment_config = {'mode': mode, 'align_every': align_every,
                                 'projection_tol': projection_tol,
                                 'metric': 'adam_diagonal', 'state_alignment': 'full_first_moment'}
        self.completed_steps = 0
        self.last_alignment = {}
        self._components = None
        self._ready = False
        self._validate_groups()

    def _validate_groups(self):
        for group in self.param_groups:
            if (group['weight_decay'] != 0 or group['amsgrad'] or group['maximize']
                    or group['capturable'] or group['differentiable'] or group.get('fused')):
                raise ValueError('Fast-UGA requires ordinary Adam without weight decay or AMSGrad')
            if not isinstance(group['lr'], (int, float)) or not math.isfinite(group['lr']) or group['lr'] < 0:
                raise ValueError('Fast-UGA requires a finite scalar learning rate')
            if group['eps'] <= 0 or not math.isfinite(group['eps']):
                raise ValueError('Fast-UGA requires positive finite Adam epsilon')
            for parameter in group['params']:
                if parameter.is_complex() or parameter.dtype not in (torch.float32, torch.float64):
                    raise ValueError('Fast-UGA requires real FP32 or FP64 parameters')

    @property
    def needs_components(self):
        return self.completed_steps % self.alignment_config['align_every'] == 0

    def backward(self, intensity, edge, *, accumulate=False):
        if self._ready and not accumulate:
            raise RuntimeError('Call step before preparing another update')
        if accumulate and not self._ready:
            raise RuntimeError('Start an update with backward before accumulating')
        if not self.needs_components:
            (intensity + edge).backward()
            self._components = None
        else:
            parameters = [p for group in self.param_groups for p in group['params'] if p.requires_grad]
            first = (torch.autograd.grad(intensity, parameters, retain_graph=True, allow_unused=True)
                     if intensity.requires_grad else (None,) * len(parameters))
            second = (torch.autograd.grad(edge, parameters, allow_unused=True)
                      if edge.requires_grad else (None,) * len(parameters))
            if not accumulate:
                self._components = {}
            for parameter, a, b in zip(parameters, first, second):
                # Projection needs both full-batch normals, not just the summed Adam gradient.
                if accumulate:
                    old_a, old_b = self._components[parameter]
                    if old_a is not None:
                        a = old_a if a is None else old_a + a
                    if old_b is not None:
                        b = old_b if b is None else old_b + b
                self._components[parameter] = (a, b)
                if a is None and b is None:
                    parameter.grad = None
                elif a is None:
                    parameter.grad = b.detach().clone()
                elif b is None:
                    parameter.grad = a.detach().clone()
                else:
                    parameter.grad = a.detach() + b.detach()
        self._ready = True

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or not self._ready:
            raise RuntimeError('Use backward(intensity, edge) before each step; closures are unsupported')
        self._validate_groups()
        aligned = self.alignment_config['mode'] == 'uga' and self.needs_components
        originals = {}
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is not None:
                    if parameter.grad.is_sparse or not bool(torch.isfinite(parameter.grad).all()):
                        raise ValueError('Fast-UGA requires finite dense gradients')
                    if aligned:
                        originals[parameter] = parameter.detach().clone()
        super().step()
        groups = []
        if aligned:
            for group in self.param_groups:
                parameters = [p for p in group['params'] if p in originals]
                if not parameters:
                    continue
                beta1, beta2 = group['betas']
                directions, metrics, gradient_rows, corrections = [], [], [[], []], []
                for parameter in parameters:
                    state = self.state[parameter]
                    count = float(state['step'])
                    correction = 1 - beta1 ** count
                    denominator = state['exp_avg_sq'].sqrt() / math.sqrt(1 - beta2 ** count) + group['eps']
                    directions.append((state['exp_avg'] / correction / denominator).flatten())
                    metrics.append(denominator.flatten())
                    corrections.append(correction)
                    for index, gradient in enumerate(self._components[parameter]):
                        gradient_rows[index].append((torch.zeros_like(parameter) if gradient is None else gradient).flatten())
                direction = torch.cat(directions)
                normals = torch.stack([torch.cat(row) for row in gradient_rows])
                metric = torch.cat(metrics)
                projected, info = project_update(direction, normals, metric, self.alignment_config['projection_tol'])
                info['raw_gradient_dot'] = float((normals[0].double() * normals[1].double()).sum())
                info['update_norm_before'] = float(direction.double().norm())
                info['update_norm_after'] = float(projected.double().norm())
                if info['projected']:
                    offset = 0
                    for parameter, denominator, correction in zip(parameters, metrics, corrections):
                        size = parameter.numel()
                        applied = projected[offset:offset + size].reshape_as(parameter)
                        parameter.copy_(originals[parameter]).add_(applied, alpha=-group['lr'])
                        self.state[parameter]['exp_avg'].copy_(applied * denominator.reshape_as(parameter) * correction)
                        offset += size
                groups.append(info)
        self.completed_steps += 1
        self.last_alignment = {'step': self.completed_steps, 'alignment_checked': aligned,
                               'projected_groups': sum(info['projected'] for info in groups),
                               'fallback_groups': sum(info['fallback'] for info in groups), 'groups': groups}
        self._components = None
        self._ready = False

    def state_dict(self):
        if self._ready:
            raise RuntimeError('Save optimizer state after completing the update')
        result = super().state_dict()
        result['update_alignment'] = {**self.alignment_config, 'completed_steps': self.completed_steps}
        return result

    def load_state_dict(self, state_dict):
        state = copy.deepcopy(state_dict)
        metadata = state.pop('update_alignment', None)
        if metadata is None or {k: v for k, v in metadata.items() if k != 'completed_steps'} != self.alignment_config:
            raise ValueError('Update alignment settings do not match the saved optimizer')
        self.completed_steps = metadata['completed_steps']
        super().load_state_dict(state)
        self._validate_groups()
        self._components = None
        self._ready = False
