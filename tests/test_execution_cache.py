"""Choice-cache replay, stale-input rejection, memory checks and process reuse."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import edc.ed.autolayout as auto
import edc.ed.execution as execution
import edc.ed.execution_cache as cache
import edc.ed.glayout as gl
import edc.lattice.clusters as L


OPTIONS = dict(expected_products=200, max_layouts=2, repeats=1,
               sample_seconds=.0001, max_calls_per_sample=2, tuning_seconds=5.)


class ExecutionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'choice.json'
        self.cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        self.model = self.cl.heisenberg(1., .2)
        self.args = (self.model, 6, self.cl, (0., 0.), 'X0', 1)

    def select(self, **kwargs):
        return cache.choose_execution_cached(*self.args, cache_path=self.path,
                                             **dict(OPTIONS, **kwargs))

    def assert_same_products(self, a, b):
        self.assertEqual(a.parts, b.parts)
        rng = np.random.default_rng(713)
        x = rng.standard_normal(a.dim).astype(a.dtype)
        if not a.real:
            x += 1j*rng.standard_normal(a.dim)
        for accumulate in (False, True):
            ya = np.full(a.dim, .375, a.dtype)
            yb = ya.copy()
            a.matvec(x, ya, accumulate=accumulate)
            b.matvec(x, yb, accumulate=accumulate)
            np.testing.assert_array_equal(ya, yb)

    def test_hit_reuses_choice_without_pilot_and_remains_live_after_retune(self):
        original, first = self.select()
        self.assertFalse(first['cache_hit'])
        self.assertIsNone(first['cache_write_error'])
        selected = next(row for row in first['measurements']
                        if row['candidate_id'] == first['selected_candidate_id']
                        and row['strategy'] == first['selected_strategy'])
        self.assertEqual(first['one_shot_expected_seconds_including_pilot'],
                         first['total_seconds_before_solve']
                         + OPTIONS['expected_products']*selected['median_product_seconds'])
        self.assertGreater(first['total_seconds_before_solve'], first['selector_total_seconds_before_solve'])
        with mock.patch.object(execution, 'choose_execution', autospec=True,
                               side_effect=AssertionError('cache hit must not retune')) as tuned:
            replay, report = self.select()
        tuned.assert_not_called()
        self.assertTrue(report['cache_hit'])
        self.assertFalse(report['timing_evidence_valid'])
        self.assertFalse(report['calibration_is_current_measurement'])
        self.assertEqual(report['pilot_seconds'], 0.)
        self.assertEqual(report['measurements'], [])
        self.assertGreater(report['total_seconds_before_solve'], report['final_engine_setup_seconds'])
        self.assert_same_products(original, replay)
        changed = self.cl.heisenberg(1., -.31)
        original.retune(changed); replay.retune(changed)
        self.assertTrue(report['retuned_since_selection'])
        self.assertFalse(report['construction_admission_valid_for_current_model'])
        self.assert_same_products(original, replay)

    def test_complex_nonzero_momentum_replay(self):
        cl = L.LatticeCluster('kagome', (3, 0), (0, 1))
        args = (cl.heisenberg(1., .2), 4, cl, (2*np.pi/3, 0.), 'X0', 0)
        a, _ = cache.choose_execution_cached(*args, cache_path=self.path, **OPTIONS)
        b, r = cache.choose_execution_cached(*args, cache_path=self.path, **OPTIONS)
        self.assertFalse(a.real)
        self.assertTrue(r['cache_hit'])
        self.assert_same_products(a, b)

    def test_set_and_frozenset_point_ops_match_the_core_api(self):
        original, first = self.select(point_ops={'E'})
        self.assertFalse(first['cache_hit'])
        replay, report = self.select(point_ops=frozenset({'E'}))
        self.assertTrue(report['cache_hit'])
        self.assert_same_products(original, replay)

    def test_model_work_and_declared_target_changes_invalidate(self):
        self.select()
        changed_model = self.cl.heisenberg(1., .3)
        with mock.patch.object(execution, 'choose_execution', autospec=True,
                               side_effect=RuntimeError('fresh selection requested')) as tuned:
            with self.assertRaisesRegex(RuntimeError, 'fresh selection requested'):
                self.select(expected_products=201)
            with self.assertRaisesRegex(RuntimeError, 'fresh selection requested'):
                cache.choose_execution_cached(changed_model, *self.args[1:],
                                               cache_path=self.path, **OPTIONS)
            with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '91'}):
                with self.assertRaisesRegex(RuntimeError, 'fresh selection requested'):
                    self.select()
            self.assertEqual(tuned.call_count, 3)

    def test_corrupted_records_and_invalid_parts_do_not_construct_cached_engine(self):
        self.select()
        record = json.loads(self.path.read_text())
        invalids = ['{', json.dumps({'format_version':1, 'fingerprint':None}),
                    ' '*(cache.MAX_CACHE_BYTES+1)]
        bad = copy.deepcopy(record)
        bad['decision']['parts'][0][0] = bad['decision']['parts'][0][1]
        bad['decision_sha256'] = cache._digest(bad['decision'])
        invalids.append(json.dumps(bad))
        bad = copy.deepcopy(record); bad['calibration'] = None
        invalids.append(json.dumps(bad))
        for data in invalids:
            with self.subTest(size=len(data)):
                self.path.write_text(data)
                with (mock.patch.object(execution, 'choose_execution', autospec=True,
                                        side_effect=RuntimeError('fresh selection requested')),
                      mock.patch.object(gl, 'LayoutEngine', side_effect=AssertionError('invalid cached engine instantiated'))):
                    with self.assertRaisesRegex(RuntimeError, 'fresh selection requested'):
                        self.select()

    def test_current_memory_guard_rejects_forged_prior_admission(self):
        self.select()
        record = json.loads(self.path.read_text())
        opts = cache._options(*self.args, dict(OPTIONS, memory_budget_bytes=1))
        record['fingerprint'] = cache._fingerprint(*self.args, opts)
        self.path.write_text(json.dumps(record))
        with mock.patch.object(gl, 'LayoutEngine', side_effect=AssertionError('over-budget engine instantiated')):
            with self.assertRaisesRegex(ValueError, 'memory/index guards'):
                self.select(memory_budget_bytes=1)

    def test_write_failure_is_explicit_and_does_not_lose_engine(self):
        with mock.patch.object(cache, '_write', side_effect=PermissionError('test denied')):
            engine, report = self.select()
        self.assertIn('PermissionError', report['cache_write_error'])
        self.assertGreater(engine.dim, 0)
        x, y = np.ones(engine.dim, engine.dtype), np.empty(engine.dim, engine.dtype)
        engine.matvec(x, y)
        self.assertTrue(np.isfinite(y).all())

    def test_fresh_process_replays_without_fresh_timing(self):
        self.select()
        code = '''
import json, sys
import edc.ed.execution_cache as cache
import edc.lattice.clusters as L
cl=L.LatticeCluster('kagome',(2,0),(0,2))
e,r=cache.choose_execution_cached(cl.heisenberg(1.,.2),6,cl,(0.,0.),'X0',1,
    cache_path=sys.argv[1],**json.loads(sys.argv[2]))
print(json.dumps(dict(hit=r['cache_hit'],fresh=r['calibration_is_current_measurement'],
                     pilot=r['pilot_seconds'],dimension=e.dim)))
'''
        p = subprocess.run([sys.executable, '-c', code, str(self.path), json.dumps(OPTIONS)],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           cwd=Path(__file__).resolve().parents[1], check=True)
        result = json.loads(p.stdout)
        self.assertTrue(result['hit'])
        self.assertFalse(result['fresh'])
        self.assertEqual(result['pilot'], 0.)

    def test_real_cli_cache_route_and_full_json_report(self):
        import edc.cli as cli
        source = '''lattice kagome a1=2,0 a2=0,2
couplings J1=1 J2=0.2
sector Sz=0 k=0,0 irrep=X0 flip=+1
solve engine=layout device=cpu tol=1e-12
'''
        spec = cli.parse(source)
        spec['solve'].update(execution_policy='measured', execution_cache=str(self.path),
                             execution_repeats='1', layout_candidates='2',
                             layout_tuning_seconds='5', expected_products='200')
        a, b = cli.run(spec), cli.run(spec)
        self.assertFalse(a['execution_selection']['cache_hit'])
        self.assertTrue(b['execution_selection']['cache_hit'])
        self.assertFalse(b['execution_selection']['timing_evidence_valid'])
        self.assertEqual(a['dim'], b['dim'])
        self.assertEqual(a['E'], b['E'])
        json.dumps(b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
