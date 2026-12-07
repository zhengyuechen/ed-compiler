"""edc.umps.excitations.level_record without a GPU: the function is extracted from the source, because importing the module
needs CuPy.  What is checked is the invariant that made the audit find a data problem: a run made with
residuals='estimate' must never produce a record that reads as if its residuals were measured."""
import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent/'src'/'edc/umps/excitations.py'


def load(name):
    """The source of one top-level function of edc.umps.excitations.py, exec'd on its own."""
    tree = ast.parse(SRC.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), 'exec'), ns)
    return ns[name]


level_record = load('level_record')


def lv(q, est, tru):
    return dict(level=q, residual_estimate=est, residual_true=tru)


class LevelRecord(unittest.TestCase):
    def test_estimate_only_is_not_labelled_true(self):
        r = level_record(dict(residuals='estimate', levels=[lv(0, 3e-7, None), lv(1, 2e-6, None)]))
        self.assertIsNone(r['residual_true'])
        self.assertIsNone(r['true_residuals'])
        self.assertEqual(r['residual_estimate'], [3e-7, 2e-6])
        self.assertEqual(r['residual_mode'], 'estimate')

    def test_true_run_keeps_both(self):
        r = level_record(dict(residuals='true', levels=[lv(0, 3e-7, 3.1e-7), lv(1, 2e-6, 2.2e-6)]))
        self.assertEqual(r['residual_true'], [3.1e-7, 2.2e-6])
        self.assertEqual(r['true_residuals'], [3.1e-7, 2.2e-6])      # the older key, same value
        self.assertEqual(r['residual_estimate'], [3e-7, 2e-6])

    def test_partial_measurement_does_not_look_complete(self):
        r = level_record(dict(residuals='true', levels=[lv(0, 3e-7, 3.1e-7)])
                         | dict(levels=[lv(0, 3e-7, 3.1e-7), lv(1, 2e-6, None)]))
        self.assertIsNone(r['residual_true'])

    def test_levels_sorted_and_empty_is_safe(self):
        r = level_record(dict(residuals='estimate', levels=[lv(1, 2e-6, None), lv(0, 3e-7, None)]))
        self.assertEqual(r['residual_estimate'], [3e-7, 2e-6])
        r = level_record(dict(levels=[]))
        self.assertEqual(r, dict(residual_mode=None, residual_estimate=[], residual_true=None, true_residuals=None))


if __name__ == '__main__':
    unittest.main()
