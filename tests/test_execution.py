"""Focused checks for opt-in joint layout and ordinary scalar ED selection."""
import copy
import gc
import json
import unittest
import weakref
from unittest import mock

import numpy as np

import edc
import edc.ed.autolayout as auto
import edc.ed.execution as plan
import edc.ed.glayout as gl
import edc.lattice.clusters as L
import edc.ed.sub as edc_sub


def problem(complex_sector=False):
    if complex_sector:
        cl = L.LatticeCluster('kagome', (3, 0), (0, 1))
        k, nup, flip = (2*np.pi/3, 0.), 4, 0
    else:
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        k, nup, flip = (0., 0.), 6, 1
    irrep = next(iter(cl.irrep_table(k)))
    return cl.heisenberg(1., .2), nup, cl, k, irrep, flip


def dense(engine):
    dtype = engine.dtype if hasattr(engine, 'dtype') else (np.float64 if engine.real else np.complex128)
    H = np.empty((engine.dim, engine.dim), dtype)
    x, y = np.zeros(engine.dim, dtype), np.empty(engine.dim, dtype)
    for j in range(engine.dim):
        x[:] = 0
        x[j] = 1
        engine.matvec(x, y)
        H[:, j] = y
    return H


FAST = dict(max_layouts=2, repeats=2, sample_seconds=.0001,
            max_calls_per_sample=2, tuning_seconds=30., chunk=2048)


class ExecutionTests(unittest.TestCase):
    def test_real_complex_spectra_and_complete_cost_report(self):
        for complex_sector in (False, True):
            with self.subTest(complex_sector=complex_sector):
                args = problem(complex_sector)
                e, report = plan.choose_execution(*args, **FAST)
                self.assertEqual(not e.real, complex_sector)
                sub = edc_sub.SubEngine(*args, device='cpu', stored=False)
                H = dense(e)
                np.testing.assert_allclose(H, H.conj().T, atol=3e-12, rtol=0)
                np.testing.assert_allclose(np.linalg.eigvalsh(H), np.linalg.eigvalsh(dense(sub)),
                                           atol=3e-11, rtol=0)
                winner = min(report['measurements'], key=lambda r:
                             (r['deployment_score_seconds'], r['candidate_id'], r['strategy'] != 'original'))
                self.assertEqual((report['selected_candidate_id'], report['selected_strategy']),
                                 (winner['candidate_id'], winner['strategy']))
                self.assertIn(report['baseline_candidate_id'], report['completed_candidate_ids'])
                for row in report['measurements']:
                    self.assertTrue(1 <= row['completed_samples'] <= FAST['repeats'])
                    self.assertEqual(row['deployment_score_seconds'],
                                     row['setup_seconds']+200*row['median_product_seconds'])
                    c = next(c for c in report['candidates'] if c['candidate_id'] == row['candidate_id'])
                    self.assertEqual(row['private_numeric_bytes']+row['metadata_bytes'],
                                     c['strategy_admission'][row['strategy']]['private_bytes'])
                self.assertGreaterEqual(report['pilot_seconds'], report['common_preparation_seconds'])
                self.assertGreaterEqual(report['total_seconds_before_solve'],
                                        report['planning_seconds']+report['pilot_seconds']+report['final_setup_seconds'])
                self.assertEqual(report['one_shot_expected_seconds_including_pilot'],
                                 report['total_seconds_before_solve']+200*winner['median_product_seconds'])
                self.assertFalse(report['whole_job_memory_limit'])
                self.assertIn('Krylov', report['memory_budget_scope'])
                self.assertIn('accumulate=True', report['product_mode'])
                self.assertTrue(report['measured_dispatch_includes_runtime_guards'])
                self.assertTrue(e.matvec.timing_evidence_valid)
                self.assertIs(e.execution_selection_report, report)
                json.dumps(report)

    def test_crossed_selection_does_not_assume_native_or_baseline_wins(self):
        args = problem()
        candidates = auto.analyze_candidates(*args, chunk=2048)
        baseline = next(c for c in candidates if c['baseline'])
        other = min((c for c in candidates if c['eligible'] and not c['baseline']),
                    key=lambda c: c['estimated_cpu_traffic_bytes'])
        self.assertNotEqual(baseline['p'], other['p'])
        seen = set()
        def controlled(fn, x, y, calls, deadline):
            seen.add((fn.engine.p, fn.strategy))
            if fn.engine.p == other['p']:
                return (.000001 if fn.strategy == 'original' else .000008), 1
            return (.000002 if fn.strategy == 'native' else .000009), 1
        with mock.patch.object(plan, '_sample', side_effect=controlled):
            e, report = plan.choose_execution(*args, expected_products=10**7, **FAST)
        self.assertEqual(report['selected_candidate_id'], other['candidate_id'])
        self.assertEqual(report['selected_strategy'], 'original')
        self.assertEqual(seen, {(baseline['p'], 'original'), (baseline['p'], 'native'),
                                (other['p'], 'original'), (other['p'], 'native')})
        x, y = plan._vectors(e, 42)
        ref = np.empty_like(y)
        e.original_matvec(x, ref)
        e.matvec(x, y)
        np.testing.assert_allclose(y, ref, atol=3e-12, rtol=2e-13)

    def test_original_baseline_survives_native_memory_rejection(self):
        args = problem()
        baseline = next(c for c in auto.analyze_candidates(*args, chunk=2048) if c['baseline'])
        e, report = plan.choose_execution(*args, memory_budget_bytes=baseline['guarded_peak_bytes'],
                                          **dict(FAST, max_layouts=1))
        self.assertEqual(report['selected_candidate_id'], baseline['candidate_id'])
        self.assertEqual(report['selected_strategy'], 'original')
        c = next(c for c in report['candidates'] if c['baseline'])
        self.assertTrue(c['strategy_admission']['original']['eligible'])
        self.assertFalse(c['strategy_admission']['native']['eligible'])
        self.assertIn('execution_private_memory_guard', c['strategy_admission']['native']['rejections'])
        self.assertEqual(e.matvec.budget, 0)
        with mock.patch.object(plan, '_prepare_shared', side_effect=AssertionError('prepared before admission')):
            with self.assertRaisesRegex(ValueError, 'construction memory/index guards'):
                plan.choose_execution(*args, memory_budget_bytes=1)
            with self.assertRaisesRegex(ValueError, 'CPU'):
                plan.choose_execution(*args, device='gpu')
        with self.assertRaisesRegex(ValueError, 'two reserved vectors'):
            plan.choose_execution(*args, reserve_vectors=1)
        with self.assertRaisesRegex(ValueError, 'finite and positive'):
            plan.choose_execution(*args, tuning_seconds=float('inf'))

    def test_shared_preparation_and_one_engine_lifetime(self):
        args = problem()
        prepared, refs = [], []
        real_prepare, real_init = plan._prepare_shared, gl.LayoutEngine.__init__
        def prepare(real):
            result = real_prepare(real)
            prepared.append(True)
            return result
        def init(engine, *a, **kw):
            self.assertTrue(prepared, 'engine constructed before common compilation')
            self.assertFalse(any(ref() is not None for ref in refs), 'previous pilot engine retained')
            real_init(engine, *a, **kw)
            refs.append(weakref.ref(engine))
        with mock.patch.object(plan, '_prepare_shared', side_effect=prepare), \
             mock.patch.object(gl.LayoutEngine, '__init__', new=init):
            e, report = plan.choose_execution(*args, **FAST)
        self.assertEqual(len(refs), len(report['completed_candidate_ids'])+1)
        self.assertTrue(all(ref() is None for ref in refs[:-1]))
        self.assertIs(refs[-1](), e)
        self.assertEqual(len(report['common_preparation_variants']), 4)
        self.assertEqual(report['max_large_engines_retained'], 1)

    def test_install_retune_zero_and_reinstall_are_numerically_safe(self):
        for complex_sector in (False, True):
            args = problem(complex_sector)
            e = gl.LayoutEngine(*args)
            report = {'timing_evidence_valid': True}
            plan.install_scalar_execution(e, 'native', report, 2**20)
            fn = e.matvec
            self.assertTrue(fn.timing_evidence_valid)
            e.retune(args[2].heisenberg(.7, -.13))
            self.assertFalse(report['timing_evidence_valid'])
            self.assertFalse(report['construction_admission_valid_for_current_model'])
            x, y = plan._vectors(e, 119)
            expected = np.empty_like(y)
            e.original_matvec(x, expected)
            fn(x, y)
            np.testing.assert_allclose(y, expected, atol=3e-12, rtol=2e-13)
            y[:] = x
            fn(x, y, accumulate=True)
            np.testing.assert_allclose(y, x+expected, atol=3e-12, rtol=2e-13)
            e.retune(edc.SpinHalfModel(e.N))
            fn(x, y)
            np.testing.assert_array_equal(y, np.zeros_like(y))
            y[:] = x
            fn(x, y, accumulate=True)
            np.testing.assert_array_equal(y, x)
            historical = {'timing_evidence_valid': False}
            plan.install_scalar_execution(e, 'original', historical, 0)
            self.assertFalse(e.matvec.timing_evidence_valid)
            e.retune(args[0])
            e.original_matvec(x, expected)
            e.matvec(x, y)
            np.testing.assert_allclose(y, expected, atol=3e-12, rtol=2e-13)
        gc.collect()

    def test_private_workspace_guard_refreshes_on_retune(self):
        cl = L.LatticeCluster('square', (4, 0), (0, 4))
        e = gl.LayoutEngine(cl.heisenberg(0., 1.), 8, cl, (0., 0.), 'X0', 1)
        budget = plan._live_extra_bytes(e, 'native')
        with self.assertRaisesRegex(MemoryError, 'private vector/metadata allowance'):
            plan.install_scalar_execution(e, 'native', {}, budget-1)
        report = {'timing_evidence_valid': True}
        plan.install_scalar_execution(e, 'native', report, budget)
        x, y = plan._vectors(e, 4)
        e.matvec(x, y)
        self.assertEqual(e.matvec.allocated_numeric_workspace_bytes+e.matvec.metadata_bytes, budget)
        e.retune(cl.heisenberg(1., .3))
        self.assertGreater(e.matvec.workspace_bytes, budget)
        with self.assertRaisesRegex(MemoryError, 'reselect execution'):
            e.matvec(x, y)
        self.assertFalse(report['timing_evidence_valid'])

    def test_invalid_retune_is_rejected_before_engine_or_evidence_changes(self):
        cases = [(problem(), None), (problem(True), None)]
        real_args = problem()
        alternate = next(c['parts'] for c in auto.analyze_candidates(*real_args)
                         if c['p'] == 6)
        cases.append((real_args, alternate))
        for args, parts in cases:
            for strategy in ('original', 'native'):
                with self.subTest(complex_sector=args[3] != (0., 0.), parts=parts,
                                  strategy=strategy):
                    e = gl.LayoutEngine(*args, parts=parts)
                    report = {'timing_evidence_valid': True}
                    plan.install_scalar_execution(e, strategy, report, 2**20)
                    x, before = plan._vectors(e, 83)
                    e.matvec(x, before)
                    initial_bonds = e._bs
                    # Change two bonds inside the same representative pair by
                    # opposite amounts. The old aggregate coverage test accepts
                    # this even though the transformed individual bonds differ.
                    pair_bonds = next(
                        selected for q in e._bs
                        if len(selected := [bond for bond in args[0].bonds
                                            if tuple(sorted(int(e._part_of[i]) for i in bond)) == q]) >= 2)
                    asymmetric = copy.deepcopy(args[0])
                    asymmetric.heisenberg(*pair_bonds[0], .125)
                    asymmetric.heisenberg(*pair_bonds[1], -.125)
                    accepted_by_old_check = e._bondsets(asymmetric)
                    self.assertEqual(set(accepted_by_old_check), set(initial_bonds))
                    self.assertTrue(any(not np.array_equal(accepted_by_old_check[q]['JXY'], initial_bonds[q]['JXY'])
                                        for q in initial_bonds))
                    fields = copy.deepcopy(args[0])
                    fields.h[0] = .125
                    wrong_size = edc.SpinHalfModel(e.N+1)
                    for invalid, message in ((asymmetric, 'not invariant'),
                                             (fields, 'zero fields'),
                                             (wrong_size, 'same number of sites')):
                        report_before = copy.deepcopy(report)
                        with self.assertRaisesRegex(ValueError, message):
                            e.retune(invalid)
                        self.assertIs(e._bs, initial_bonds)
                        self.assertEqual(report, report_before)
                        self.assertTrue(e.matvec.timing_evidence_valid)
                        after = np.empty_like(before)
                        e.matvec(x, after)
                        np.testing.assert_array_equal(after, before)
                    # Valid symmetric retunes still apply and stale evidence.
                    e.retune(args[2].heisenberg(.6, -.17))
                    self.assertFalse(report['timing_evidence_valid'])
                    after, expected = np.empty_like(before), np.empty_like(before)
                    e.matvec(x, after)
                    e.original_matvec(x, expected)
                    np.testing.assert_allclose(after, expected, atol=3e-12, rtol=2e-13)

    def test_timing_uses_actual_lanczos_accumulation_mode(self):
        calls = []
        x, y = np.array([1., 2.]), np.array([99., 99.])
        def fn(x, y, accumulate=False):
            self.assertTrue(accumulate)
            calls.append(True)
            y += x
        _, count = plan._sample(fn, x, y, 3, float('inf'))
        self.assertEqual(count, 3)
        np.testing.assert_array_equal(y, 3*x)
        self.assertEqual(len(calls), 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
