"""Focused checks for opt-in native/fused batching on one fixed layout."""
import json
from types import SimpleNamespace
import unittest
import weakref
from unittest import mock

import numpy as np
import edc
import edc.ed.batch_plan as plan
from edc.ed.glayout import LayoutEngine
import edc.lattice.clusters as L


def make_engine(complex_sector=False):
    if complex_sector:
        cl = L.LatticeCluster('kagome', (3, 0), (0, 1))
        k, nup, flip = (2*np.pi/3, 0.), 4, 0
    else:
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        k, nup, flip = (0., 0.), 6, 1
    irrep = next(iter(cl.irrep_table(k)))
    e = LayoutEngine(cl.heisenberg(1., .2), nup, cl, k, irrep, flip)
    return cl, e


def data(e, R):
    rng = np.random.default_rng(119)
    X = rng.standard_normal((e.dim, R)).astype(e.dtype)
    if not e.real:
        X += 1j*rng.standard_normal(X.shape)
    return X


def scalar_reference(e, X):
    out = np.empty_like(X)
    for r in range(X.shape[1]):
        x = np.ascontiguousarray(X[:, r])
        y = np.empty(e.dim, e.dtype)
        e.matvec(x, y)
        out[:, r] = y
    return out


class BatchPlanTests(unittest.TestCase):
    def test_real_complex_numerics_reporting_and_measured_selection(self):
        for complex_sector in (False, True):
            _, e = make_engine(complex_sector)
            self.assertEqual(not e.real, complex_sector)
            fn, report = plan.choose_batched(e, 3, repeats=2, sample_seconds=.001,
                                            time_budget_seconds=.1, max_calls_per_sample=4)
            X = data(e, 3)
            expected = scalar_reference(e, X)
            Y = np.empty_like(X)
            self.assertIs(fn(X, Y), Y)
            np.testing.assert_allclose(Y, expected, atol=3e-12, rtol=2e-13)
            Y[:] = X
            fn(X, Y, accumulate=True)
            np.testing.assert_allclose(Y, X+expected, atol=3e-12, rtol=2e-13)
            measured = [r for r in report['candidates'] if 'median_batch_seconds' in r]
            best = min(measured, key=lambda r: (r['median_batch_seconds'], r['required_buffer_bytes']))
            self.assertEqual(report['selected_strategy'], best['strategy'])
            self.assertTrue(all(1 <= r['completed_samples'] <= 2 for r in measured))
            self.assertLessEqual(report['peak_numeric_buffer_bytes_during_pilot'], report['workspace_budget_bytes'])
            self.assertFalse(report['whole_job_memory_limit'])
            self.assertIn('native metadata', report['buffer_budget_scope'])
            self.assertTrue(fn.timing_evidence_valid)
            self.assertGreaterEqual(report['total_pilot_seconds'], sum(report[k] for k in
                                    ('common_preparation_seconds', 'pilot_array_setup_seconds',
                                     'sampling_phase_seconds', 'final_reconstruction_seconds')))
            json.dumps(report)

    def test_admission_only_paths_and_full_width_pilot_guard(self):
        _, e = make_engine()
        native_bytes = 2*e.dim*np.dtype(e.dtype).itemsize
        fn, report = plan.choose_batched(e, 3, workspace_budget_bytes=native_bytes,
                                        pilot_array_budget_bytes=0)
        self.assertEqual(report['selected_strategy'], 'native')
        self.assertEqual(report['pilot_array_bytes'], 0)
        self.assertFalse(fn.timing_evidence_valid)
        X = data(e, 3)
        Y = np.empty_like(X)
        fn(X, Y)
        np.testing.assert_allclose(Y, scalar_reference(e, X), atol=3e-12, rtol=2e-13)
        scalar, scalar_report = plan.choose_batched(e, 1, workspace_budget_bytes=0,
                                                   pilot_array_budget_bytes=0)
        self.assertEqual(scalar_report['selected_strategy'], 'fused')
        x = data(e, 1)
        y = np.empty_like(x)
        scalar(x, y)
        np.testing.assert_allclose(y, scalar_reference(e, x), atol=3e-12, rtol=2e-13)
        with self.assertRaisesRegex(ValueError, 'neither native nor fused'):
            plan.choose_batched(e, 2, workspace_budget_bytes=0)
        with mock.patch.object(plan, '_construct', side_effect=AssertionError('prepared before pilot admission')):
            with self.assertRaisesRegex(ValueError, 'full-width pilot'):
                plan.choose_batched(e, 2, pilot_array_budget_bytes=1)

    def test_sequential_sampling_respects_combined_buffer_budget(self):
        _, e = make_engine()
        fused_bytes = plan._required_buffers(e, 2, 'fused')
        created = []
        construct = plan._construct
        def track(*args):
            f = construct(*args)
            created.append(weakref.ref(f))
            return f
        with mock.patch.object(plan, '_construct', side_effect=track):
            fn, report = plan.choose_batched(e, 2, workspace_budget_bytes=fused_bytes,
                                            repeats=1, sample_seconds=.0001, time_budget_seconds=.02,
                                            max_calls_per_sample=2)
        self.assertTrue(all(ref() is None for ref in created[:-1]))
        self.assertEqual(report['sampling_order'], 'sequential_for_buffer_budget')
        self.assertLessEqual(report['peak_numeric_buffer_bytes_during_pilot'], fused_bytes)
        self.assertGreater(report['final_reconstruction_seconds'], 0)
        X = data(e, 2)
        Y = np.empty_like(X)
        fn(X, Y)
        np.testing.assert_allclose(Y, scalar_reference(e, X), atol=3e-12, rtol=2e-13)

    def test_retune_stales_evidence_but_retained_callable_is_correct(self):
        cl, e = make_engine(True)
        fn, report = plan.choose_batched(e, 2, repeats=1, sample_seconds=.0001,
                                        time_budget_seconds=.02, max_calls_per_sample=2)
        self.assertTrue(fn.timing_evidence_valid)
        e.retune(cl.heisenberg(.7, -.13))
        self.assertFalse(fn.timing_evidence_valid)
        self.assertTrue(report['retuned_since_pilot'])
        X = data(e, 2)
        expected = scalar_reference(e, X)
        inplace = X.copy()
        fn(inplace, inplace, accumulate=True)
        np.testing.assert_allclose(inplace, X+expected, atol=3e-12, rtol=2e-13)

    def test_workspace_is_readmitted_after_retune(self):
        cl = L.LatticeCluster('square', (4, 0), (0, 4))
        e = LayoutEngine(cl.heisenberg(0., 1.), 8, cl, (0., 0.), 'X0', 1)
        budget = plan._required_buffers(e, 2, 'native')+plan._required_buffers(e, 2, 'fused')
        def force_fused(fn, X, Y, calls, deadline):
            return (.001 if fn.backend == 'cpu_fused_layout' else .002), 1
        with mock.patch.object(plan, '_sample', side_effect=force_fused):
            fn, report = plan.choose_batched(e, 2, workspace_budget_bytes=budget,
                                            repeats=1, time_budget_seconds=.02)
        self.assertEqual(report['selected_strategy'], 'fused')
        e.retune(cl.heisenberg(1., .3))
        self.assertGreater(fn.workspace_bytes, budget)
        with self.assertRaisesRegex(MemoryError, 'current batch requires'):
            fn(data(e, 2), np.empty((e.dim, 2), e.dtype))
        self.assertFalse(report['timing_evidence_valid'])

    def test_empty_width_and_cpu_scope(self):
        _, e = make_engine()
        fn, report = plan.choose_batched(e, 0, workspace_budget_bytes=0, pilot_array_budget_bytes=0)
        X = np.empty((e.dim, 0), e.dtype)
        self.assertIs(fn(X, X), X)
        self.assertEqual(report['selection_basis'], 'empty_operation')
        self.assertEqual(report['pilot_array_bytes'], 0)
        with self.assertRaisesRegex(ValueError, 'CPU'):
            plan.choose_batched(SimpleNamespace(device='gpu', expand='table', fold='table'), 2)
        with self.assertRaises(ValueError):
            plan.choose_batched(e, -1)
        with self.assertRaises(ValueError):
            plan.choose_batched(e, 2, repeats=0)

    def test_selection_after_retune_to_zero_operator(self):
        _, e = make_engine()
        e.retune(edc.SpinHalfModel(e.N))
        fn, report = plan.choose_batched(e, 3, workspace_budget_bytes=0,
                                        pilot_array_budget_bytes=0)
        self.assertTrue(all(row['required_buffer_bytes'] == 0 for row in report['candidates']))
        X = data(e, 3)
        Y = X.copy()
        fn(X, Y)
        np.testing.assert_array_equal(Y, np.zeros_like(Y))
        Y[:] = X
        fn(X, Y, accumulate=True)
        np.testing.assert_array_equal(Y, X)


if __name__ == '__main__':
    unittest.main(verbosity=2)
