import copy
import importlib
import importlib.util
import unittest
from unittest.mock import patch

import torch


torch.set_num_threads(1)


class FastUGATests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('rotafusion.fast_uga'), 'Fast-UGA updater is missing')
        return importlib.import_module('rotafusion.fast_uga')

    def projection(self, u, gradients, metric):
        return self.module().project_update(
            torch.tensor(u, dtype=torch.float64),
            torch.tensor(gradients, dtype=torch.float64),
            torch.tensor(metric, dtype=torch.float64))

    def test_weighted_projection_has_hand_derived_single_constraint_solution(self):
        result, info = self.projection([-1., 0.], [[1., 1.], [0., 1.]], [4., 1.])
        torch.testing.assert_close(result, torch.tensor([-.8, .8], dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertTrue(info['projected'])
        self.assertFalse(info['fallback'])
        self.assertGreaterEqual(info['after_dot'][0], -1e-12)
        self.assertGreaterEqual(info['after_dot'][1], -1e-12)

    def test_both_constraints_project_to_origin_when_required(self):
        result, info = self.projection([-2., -3.], [[1., 0.], [0., 1.]], [2., 5.])
        torch.testing.assert_close(result, torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertFalse(info['fallback'])
        self.assertEqual(info['active_constraints'], 2)

    def test_feasible_proposal_is_returned_bitwise_unchanged(self):
        u = torch.tensor([2., 1.], dtype=torch.float32)
        result, info = self.module().project_update(u, torch.eye(2), torch.tensor([3., .5]))
        self.assertIs(result, u)
        self.assertFalse(info['projected'])

    def test_nonconflicting_gradients_do_not_bypass_adam_direction_check(self):
        gradients = [[1., 0.], [1., 1.]]
        result, info = self.projection([.1, -5.], gradients, [1., 1.])
        self.assertTrue(info['projected'])
        torch.testing.assert_close(result, torch.tensor([2.55, -2.55], dtype=torch.float64), atol=1e-12, rtol=0)

    def test_zero_opposite_collinear_and_nearly_opposite_normals(self):
        cases = [([[0., 0.], [1., 0.]], [0., 2.]),
                 ([[1., 0.], [-1., 0.]], [0., 2.]),
                 ([[1., 0.], [2., 0.]], [0., 2.]),
                 ([[1., 0.], [-1., 1e-7]], [0., 2.])]
        for gradients, expected in cases:
            with self.subTest(gradients=gradients):
                result, info = self.projection([-1., 2.], gradients, [1., 1.])
                torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.float64), atol=1e-8, rtol=0)
                self.assertFalse(info['fallback'])
        result, info = self.projection([-1., 2.], [[0., 0.], [0., 0.]], [1., 1.])
        torch.testing.assert_close(result, torch.tensor([-1., 2.], dtype=torch.float64), atol=0, rtol=0)
        self.assertFalse(info['projected'])

    def test_anisotropic_adam_metric_keeps_independent_constraints(self):
        for scale in (1e13, 1e30):
            with self.subTest(scale=scale):
                result, info = self.projection([-1., -1.], [[1., 0.], [-1., 1.]], [1., scale])
                torch.testing.assert_close(result, torch.zeros(2, dtype=torch.float64), atol=1e-10, rtol=0)
                self.assertFalse(info['fallback'])
                self.assertEqual(info['active_constraints'], 2)

    def test_large_constraint_nullspace_does_not_relax_feasibility(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                proposal = torch.tensor([-1., -1., 1e12], dtype=dtype)
                normals = torch.tensor([[1., 0., 0.], [-1., 1., 0.]], dtype=dtype)
                metric = torch.tensor([1., 1e30, 1.], dtype=dtype)
                result, info = self.module().project_update(proposal, normals, metric)
                self.assertFalse(info['fallback'])
                torch.testing.assert_close(result[:2], torch.zeros(2, dtype=dtype), atol=1e-10, rtol=0)
                self.assertEqual(result[2], proposal[2])
                self.assertTrue((normals @ result >= -1e-10).all())

    def test_projection_matches_independent_constrained_quadratic_solver(self):
        import numpy as np
        from scipy.optimize import minimize
        rng = np.random.default_rng(91)
        for _ in range(12):
            proposal = rng.normal(size=5)
            gradients = rng.normal(size=(2, 5))
            metric = np.exp(rng.normal(size=5))
            reference = minimize(lambda x: .5 * np.sum(metric * (x - proposal) ** 2),
                                 np.zeros(5), jac=lambda x: metric * (x - proposal),
                                 constraints={'type': 'ineq', 'fun': lambda x: gradients @ x,
                                              'jac': lambda x: gradients},
                                 method='SLSQP', options={'ftol': 1e-12, 'maxiter': 100})
            self.assertTrue(reference.success, reference.message)
            actual, info = self.projection(proposal, gradients, metric)
            np.testing.assert_allclose(actual.numpy(), reference.x, atol=2e-6, rtol=1e-6)
            self.assertFalse(info['fallback'])

    def test_projection_rejects_nonfinite_and_nonpositive_metric(self):
        for metric in ([0., 1.], [-1., 1.], [float('nan'), 1.]):
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                self.projection([-1., 1.], [[1., 0.], [0., 1.]], metric)

    def assert_optimizer_equal(self, left, right):
        self.assertEqual(left['param_groups'], right['param_groups'])
        self.assertEqual(left['state'].keys(), right['state'].keys())
        for index, values in left['state'].items():
            for name, value in values.items():
                other = right['state'][index][name]
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(value, other), (index, name))
                else:
                    self.assertEqual(value, other)

    def test_split_sum_matches_native_adam_with_the_same_gradients_and_groups(self):
        module = self.module()
        left = [torch.nn.Parameter(torch.tensor([.2, -.4], dtype=torch.float64)),
                torch.nn.Parameter(torch.tensor([.7], dtype=torch.float64)),
                torch.nn.Parameter(torch.tensor([9.], dtype=torch.float64))]
        right = [torch.nn.Parameter(value.detach().clone()) for value in left]
        groups_left = [{'params': left[:1], 'lr': 1e-4}, {'params': left[1:], 'lr': 3e-5}]
        groups_right = [{'params': right[:1], 'lr': 1e-4}, {'params': right[1:], 'lr': 3e-5}]
        native = torch.optim.Adam(groups_left, betas=(.9, .999), eps=1e-8)
        updater = module.UpdateAlignedAdam(groups_right, mode='split_sum', align_every=2)
        for step in range(4):
            native.zero_grad(set_to_none=True)
            updater.zero_grad(set_to_none=True)
            losses = ((right[0] - .1).square().sum() + right[1].square().sum(),
                      .5 * (right[0] + .3).square().sum())
            updater.backward(*losses)
            for a, b in zip(left, right):
                a.grad = None if b.grad is None else b.grad.clone()
            native.step()
            updater.step()
            for a, b in zip(left, right):
                self.assertTrue(torch.equal(a, b), step)
            state = updater.state_dict()
            self.assert_optimizer_equal(native.state_dict(), {k: v for k, v in state.items() if k != 'update_alignment'})
        self.assertNotIn(right[-1], updater.state)

    def test_uga_projects_actual_adam_update_and_aligns_first_moment(self):
        module = self.module()
        value = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        optimizer = module.UpdateAlignedAdam([value], align_every=1, lr=.01)
        optimizer.state[value] = {'step': torch.tensor(4.),
                                  'exp_avg': torch.tensor([-.2, 0.], dtype=torch.float64),
                                  'exp_avg_sq': torch.tensor([1., 1.], dtype=torch.float64)}
        optimizer.backward(value[0], value[1])
        optimizer.step()
        self.assertGreaterEqual(-float(value[0]), -1e-12)
        self.assertGreater(-float(value[1]), 0.)
        self.assertEqual(optimizer.last_alignment['projected_groups'], 1)
        self.assertEqual(optimizer.last_alignment['fallback_groups'], 0)
        state = optimizer.state[value]
        denominator = state['exp_avg_sq'].sqrt() / (1 - .999 ** 5) ** .5 + 1e-8
        applied = -value.detach() / .01
        torch.testing.assert_close(state['exp_avg'] / (1 - .9 ** 5) / denominator, applied, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(state['exp_avg_sq'], torch.tensor([1., 1.], dtype=torch.float64), atol=0, rtol=0)
        self.assertEqual(float(state['step']), 5.)

    def test_periodic_alignment_and_resume_preserve_next_update(self):
        module = self.module()
        value = torch.nn.Parameter(torch.tensor([.2, -.1], dtype=torch.float64))
        optimizer = module.UpdateAlignedAdam([value], align_every=2)
        self.assertTrue(optimizer.needs_components)
        optimizer.backward((value - 1).square().sum(), .5 * (value + 1).square().sum())
        optimizer.step()
        self.assertFalse(optimizer.needs_components)
        snapshot, params = copy.deepcopy(optimizer.state_dict()), value.detach().clone()
        restored_value = torch.nn.Parameter(params.clone())
        restored = module.UpdateAlignedAdam([restored_value], align_every=2)
        restored.load_state_dict(snapshot)
        self.assertFalse(restored.needs_components)
        for step in range(3):
            for parameter, updater in ((value, optimizer), (restored_value, restored)):
                updater.zero_grad(set_to_none=True)
                updater.backward((parameter - 1).square().sum(), .5 * (parameter + 1).square().sum())
                updater.step()
            self.assertTrue(torch.equal(value, restored_value), step)
            self.assertEqual(optimizer.needs_components, restored.needs_components)
            self.assertEqual(optimizer.state_dict()['update_alignment'], restored.state_dict()['update_alignment'])
        wrong = module.UpdateAlignedAdam([torch.nn.Parameter(params)], align_every=8)
        with self.assertRaises(ValueError):
            wrong.load_state_dict(snapshot)

    def test_only_one_loss_gradient_is_included_and_unused_parameters_stay_untouched(self):
        module = self.module()
        left, right, unused = [torch.nn.Parameter(torch.tensor([x], dtype=torch.float64)) for x in (.3, -.2, .9)]
        optimizer = module.UpdateAlignedAdam([left, right, unused], align_every=1)
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('CUDA forbidden')):
            optimizer.backward(left.square().sum(), right.square().sum())
            optimizer.step()
        self.assertIsNone(unused.grad)
        self.assertNotIn(unused, optimizer.state)
        self.assertEqual(float(unused), .9)
        for group in optimizer.last_alignment['groups']:
            self.assertGreaterEqual(min(group['after_dot']), -1e-12)


if __name__ == '__main__':
    unittest.main()
