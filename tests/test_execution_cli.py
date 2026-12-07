"""Exercise joint scalar execution selection through the existing model DSL."""
import json
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import edc.cli as cli


BASE = '''lattice kagome a1=2,0 a2=0,2
couplings J1=1 J2=0.2
sector Sz=0 k=0,0 irrep=X0 flip=+1
solve engine=layout device=cpu tol=1e-12
'''


def measured_spec(text=BASE):
    spec = cli.parse(text)
    spec['solve'].update(execution_policy='measured', layout_candidates='2',
                         layout_memory_mib='64', execution_repeats='2',
                         layout_tuning_seconds='2')
    return spec


class ExecutionCliTests(unittest.TestCase):
    def test_opt_in_solve_matches_default_and_reports_complete_cost(self):
        baseline = cli.run(cli.parse(BASE))
        self.assertNotIn('execution_selection', baseline)
        self.assertNotIn('layout_selection', baseline)
        result = cli.run(measured_spec())
        self.assertAlmostEqual(result['E'], baseline['E'], places=10)
        self.assertEqual(result['dim'], baseline['dim'])
        report = result['execution_selection']
        self.assertIn(report['selected_strategy'], ('original', 'native'))
        self.assertTrue(report['timing_evidence_valid'])
        self.assertEqual(report['reserved_vectors'], 4)
        self.assertFalse(report['whole_job_memory_limit'])
        self.assertIn('Krylov', report['memory_budget_scope'])
        self.assertGreaterEqual(result['seconds'], report['total_seconds_before_solve'])
        self.assertGreaterEqual(report['total_seconds_before_solve'], report['common_preparation_seconds'])
        json.dumps(result)

    def test_options_and_optional_cache_reach_the_correct_factory(self):
        import edc.ed.execution as edc_execution
        spec = measured_spec()
        spec['solve'].update(expected_products='713', layout_memory_mib='1.5',
                             layout_candidates='3', layout_tuning_seconds='0.7',
                             execution_repeats='4', reserve='9')
        kind, cl = cli.cluster(spec)
        model = cli.spin_model(spec, kind, cl)
        fake = SimpleNamespace()
        report = {'total_seconds_before_solve': 0.}
        with mock.patch.object(edc_execution, 'choose_execution', return_value=(fake, report)) as factory:
            result = cli._layout_engine(spec, model, 6, cl, (0., 0.), 'X0', 1, 'cpu', None)
        self.assertIs(result, fake)
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs['expected_products'], 713)
        self.assertEqual(kwargs['memory_budget_bytes'], 1572864)
        self.assertEqual(kwargs['max_layouts'], 3)
        self.assertEqual(kwargs['tuning_seconds'], .7)
        self.assertEqual(kwargs['repeats'], 4)
        self.assertEqual(kwargs['reserve_vectors'], 9)
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertIs(fake.execution_selection_report, report)
        cached_factory = mock.Mock(return_value=(fake, dict(report, cache_hit=True)))
        cache_module = SimpleNamespace(choose_execution_cached=cached_factory)
        spec['solve']['execution_cache'] = 'explicit-choice-cache.json'
        with mock.patch.dict('sys.modules', {'edc.ed.execution_cache': cache_module}):
            with mock.patch.object(edc_execution, 'choose_execution', side_effect=AssertionError('wrong dispatch')):
                cli._layout_engine(spec, model, 6, cl, (0., 0.), 'X0', 1, 'cpu', None)
        self.assertEqual(cached_factory.call_args.kwargs['cache_path'], 'explicit-choice-cache.json')
        self.assertTrue(fake.execution_selection_report['cache_hit'])

    def test_points_and_family_scans_keep_correct_retunes_and_stale_evidence(self):
        points = measured_spec(BASE+'scan J2=0.05:0.2:3 method=points\n')
        result = cli.run(points)
        baseline = cli.run(cli.parse(BASE))
        self.assertAlmostEqual(result['E'][-1], baseline['E'], places=10)
        self.assertFalse(result['execution_selection']['timing_evidence_valid'])
        json.dumps(result)

        # More than 400 states exercises the actual reduced-basis family path,
        # instead of its small-sector dense/points shortcut.
        family_text = BASE.replace('a1=2,0 a2=0,2', 'a1=3,0 a2=0,2')
        family = measured_spec(family_text+'scan J2=0.05:0.2:3 method=family tol=1e-8 basis=16 audit=1\n')
        selected = cli.run(family)
        reference = cli.run(cli.parse(family_text+'scan J2=0.05:0.2:3 method=points\n'))
        self.assertGreater(selected['dim'], 400)
        self.assertEqual(selected['method'], 'family')
        np.testing.assert_allclose(selected['E'], reference['E'], atol=1e-7, rtol=0)
        self.assertFalse(selected['execution_selection']['timing_evidence_valid'])
        json.dumps(selected)

    def test_explicit_requests_cannot_be_silently_ignored(self):
        cases = [
            ({'layout_policy': 'estimated'}, 'mutually exclusive'),
            ({'execution_policy': 'estimated'}, 'supports measured'),
            ({'engine': 'sub'}, 'execution_policy requires'),
            ({'engine': 'rows'}, 'execution_policy requires'),
            ({'engine': 'layout3'}, 'execution_policy requires'),
            ({'method': 'dmrg'}, 'execution_policy requires'),
            ({'device': 'gpu'}, 'CPU'),
            ({'devices': '0,1'}, 'CPU'),
            ({'fold': 'fly'}, 'table/table'),
            ({'expand': 'fly'}, 'table/table'),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes):
                spec = measured_spec()
                spec['solve'].update(changes)
                with self.assertRaisesRegex(ValueError, message):
                    cli.run(spec)
        spec = measured_spec()
        spec['model'] = ('hubbard', {})
        with self.assertRaisesRegex(ValueError, 'execution_policy requires'):
            cli.run(spec)
        for policy in (None, 'estimated'):
            spec = cli.parse(BASE)
            spec['solve']['execution_cache'] = 'not-used.json'
            if policy:
                spec['solve']['layout_policy'] = policy
            with self.assertRaisesRegex(ValueError, 'execution_cache requires'):
                cli.run(spec)


if __name__ == '__main__':
    unittest.main(verbosity=2)
