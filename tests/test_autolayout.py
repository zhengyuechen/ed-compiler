#!/usr/bin/env python3
"""Independent spectra and exact symbolic layout counts for the planner.

Run with one CPU/thread; no GPU or external numerical package beyond the repo
dependencies is needed. Different partitions have different bases.
"""
import math
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.lattice.clusters as L
import edc.ed.sub as edc_sub


def dense(engine):
    H = np.zeros((engine.dim, engine.dim), dtype=engine.dtype if hasattr(engine, 'dtype') else (np.float64 if engine.real else np.complex128))
    x, y = np.zeros(engine.dim, H.dtype), np.zeros(engine.dim, H.dtype)
    for j in range(engine.dim):
        x[:] = 0
        x[j] = 1
        engine.matvec(x, y)
        H[:, j] = y
    return H


class AutoLayoutTests(unittest.TestCase):
    def test_discovery_adds_valid_block_systems_and_retains_default(self):
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        perms, _, _ = cl.group((0., 0.), 'X0')
        candidates = auto.discover_partitions(cl, perms)
        self.assertTrue(candidates[0]['baseline'])
        self.assertEqual(candidates[0]['parts'], gl.candidate_parts(cl)[0])
        self.assertTrue(any(c['p'] == 6 for c in candidates))
        self.assertEqual(len({_key(c['parts']) for c in candidates}), len(candidates))
        for c in candidates:
            self.assertTrue(gl.valid_parts(c['parts'], perms))
            self.assertEqual(sorted(t for q in c['parts'] for t in q), list(range(cl.N)))

    def test_burnside_sizes_without_enumerating_spin_states(self):
        # A 36-site preflight is entirely combinatorial; no LayoutEngine exists.
        cl = L.LatticeCluster('kagome', (2, 2), (-2, 4))
        with mock.patch.object(gl, 'LayoutEngine', side_effect=AssertionError('enumerated layout')):
            rows = auto.analyze_candidates(cl.heisenberg(1.), 18, cl, (0., 0.), 'X0', 1)
        self.assertTrue(rows)
        self.assertTrue(all(isinstance(c['dimension'], int) for c in rows))
        self.assertTrue(any(not c['eligible'] for c in rows))

    def test_exact_counts_match_actual_tables_and_independent_spectra(self):
        cases = [
            ('kagome', (2, 0), (0, 2), (0., 0.), 6, 1),
            ('kagome', (2, 0), (0, 2), (0., 0.), 6, -1),
            ('kagome', (2, 0), (0, 2), (0., 0.), 7, 0),
            ('kagome', (3, 0), (0, 1), (2*math.pi/3, 0.), 4, 0),
            ('square', (4, 0), (0, 4), (0., 0.), 8, 1),
            ('triangular', (3, 0), (0, 3), (2*math.pi/3, 0.), 4, 0),
        ]
        for kind, A, B, k, nup, flip in cases:
            cl = L.LatticeCluster(kind, A, B)
            irrep = next(iter(cl.irrep_table(k)))
            model = cl.heisenberg(1., .17)
            rows = auto.analyze_candidates(model, nup, cl, k, irrep, flip)
            self.assertTrue(rows)
            sub = edc_sub.SubEngine(model, nup, cl, k, irrep, flip, device='cpu', stored=False)
            ref = np.linalg.eigvalsh(dense(sub))
            for c in rows:
                with self.subTest(kind=kind, nup=nup, flip=flip, p=c['p'], k=k):
                    e = gl.LayoutEngine(model, nup, cl, k, irrep, flip,
                                        parts=c['parts'], device='cpu', chunk=2048)
                    self.assertEqual(c['dimension'], e.dim)
                    self.assertEqual(e.dim, sub.dim)
                    self.assertEqual(c['expanded_entries'], sum(e.expanded.values()))
                    for item in c['layouts']:
                        q = tuple(item['pair'])
                        lay = e._lays[q]
                        self.assertEqual(item['entries'], lay.nexp)
                        transitions = sum(2*math.comb(2*e.w-2, n2-1)*int(lay._Mc[n2])
                                          for n2 in range(1, 2*e.w))
                        self.assertEqual(item['transition_entries_per_bond'], transitions)
                    H = dense(e)
                    np.testing.assert_allclose(H, H.conj().T, atol=3e-12, rtol=0)
                    np.testing.assert_allclose(np.linalg.eigvalsh(H), ref, atol=3e-11, rtol=0)

    def test_memory_guard_and_noninvariant_model(self):
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        model = cl.heisenberg(1.)
        with self.assertRaisesRegex(ValueError, 'memory/index guard'):
            auto.choose_layout(model, 6, cl, (0., 0.), 'X0', 1, memory_budget_bytes=1)
        model.zz(0, 1, .13)
        with self.assertRaisesRegex(ValueError, 'not invariant'):
            auto.analyze_candidates(model, 6, cl, (0., 0.), 'X0', 1)

    def test_measured_choice_is_bounded_and_accounts_for_setup(self):
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        e, report = auto.choose_layout(cl.heisenberg(1.), 6, cl, (0., 0.), 'X0', 1,
                                      policy='measured', max_measured_candidates=2,
                                      expected_matvecs=0, timing_repeats=3)
        self.assertLessEqual(len(report['measurements']), 2)
        winner = min(report['measurements'], key=lambda c: c['setup_plus_expected_matvec_seconds'])
        self.assertEqual(report['selected_candidate_id'], winner['candidate_id'])
        self.assertEqual(winner['setup_plus_expected_matvec_seconds'], winner['setup_seconds'])
        self.assertGreater(report['total_seconds_before_solve'], report['final_setup_seconds'])
        self.assertEqual(e.dim, report['candidates'][report['selected_candidate_id']]['dimension'])

    def test_common_kernel_preparation_precedes_candidate_timing(self):
        # A simulated cold compile costs 50 seconds.  Neither candidate's
        # setup score may include it; estimated mode must not prewarm at all.
        for real in (True, False):
            for policy in ('measured', 'estimated'):
                with self.subTest(real=real, policy=policy):
                    clock, events = [0.0], []
                    rows = [dict(candidate_id=i, dimension=2, real=real,
                                 eligible=True, baseline=i == 0,
                                 estimated_cpu_traffic_bytes=2-i, parts=[[i]])
                            for i in (0, 1)]

                    def analyze(*args, **kwargs):
                        clock[0] += 2.0
                        return rows

                    def prepare(scalar_real, code_dtype):
                        self.assertEqual(scalar_real, real)
                        dtype = np.dtype(code_dtype).name
                        events.append(('prepare', dtype))
                        clock[0] += 20.0 if dtype == 'uint8' else 30.0
                        return object()

                    def build(*args, parts, **kwargs):
                        if policy == 'measured':
                            self.assertEqual(events[:2], [('prepare', 'uint8'), ('prepare', 'uint16')])
                        i = parts[0][0]
                        events.append(('build', i))
                        clock[0] += 4.0 if i == 0 else 1.0
                        return SimpleNamespace(dim=2, candidate_id=i)

                    def measure(engine, **kwargs):
                        events.append(('measure', engine.candidate_id))
                        clock[0] += 3.0
                        return dict(median_seconds=.25, samples_seconds=[.25],
                                    calls_per_sample=1, repeats=1)

                    with mock.patch.object(auto, 'analyze_candidates', side_effect=analyze), \
                         mock.patch.object(gl, '_cpu_library', side_effect=prepare) as prep, \
                         mock.patch.object(gl, 'LayoutEngine', side_effect=build), \
                         mock.patch.object(auto, 'measure_matvec', side_effect=measure) as timing, \
                         mock.patch.object(auto.time, 'perf_counter', side_effect=lambda: clock[0]):
                        engine, report = auto.choose_layout(None, 1, None, (0., 0.), 'X0',
                                                            policy=policy, expected_matvecs=0,
                                                            max_measured_candidates=2, tuning_seconds=1000.)
                    self.assertEqual(engine.candidate_id, 1)
                    self.assertTrue(report['time_budget_is_soft'])
                    self.assertTrue(report['common_preparation_included_in_tuning'])
                    if policy == 'measured':
                        self.assertEqual(prep.call_count, 2)
                        self.assertEqual(timing.call_count, 2)
                        self.assertEqual(report['common_preparation_seconds'], 50.)
                        self.assertEqual(report['tuning_seconds'], 61.)
                        self.assertEqual(report['total_seconds_before_solve'], 64.)
                        self.assertEqual([m['setup_seconds'] for m in report['measurements']], [4., 1.])
                        self.assertEqual([m['setup_plus_expected_matvec_seconds'] for m in report['measurements']], [4., 1.])
                        self.assertEqual(report['common_preparation_variants'],
                                         [dict(real=real, code_dtype='uint8'), dict(real=real, code_dtype='uint16')])
                    else:
                        prep.assert_not_called()
                        timing.assert_not_called()
                        self.assertEqual(report['common_preparation_seconds'], 0.)
                        self.assertEqual(report['common_preparation_variants'], [])
                        self.assertEqual(report['tuning_seconds'], 0.)
                        self.assertEqual(report['total_seconds_before_solve'], 3.)


def _key(parts):
    return tuple(sorted(tuple(sorted(q)) for q in parts))


if __name__ == '__main__':
    unittest.main(verbosity=2)
