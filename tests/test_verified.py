"""Reject incomplete instrumentation and numerical failures. No accelerator needed."""
import json
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parents[1] / 'bench' / 'ed'
sys.path.insert(0, str(HERE))
from bench_metrics import reject
from observable_checks import thermal, excited, spectral

schema = json.loads((HERE/'verified.schema.json').read_text())
assert schema['properties']['schema']['const'] == 'symkrylov.ed/1'
cfg = dict(device='gpu', target=1e-8, energy_atol=1e-9)
mem = dict(samples=[[.01,'solve',42]], allocation_events=1, peak_allocated=32, peak_reserved=40, sampled_device_peak=42)
q = dict(energy=-10.773958600854305, energy_error=0., sector_ok=True, norm=1., rayleigh=-10.773958600854309,
         residual=3.5946653592866576e-12)
r = dict(quality=q, config=cfg, memory=mem, device='gpu', stop='projected')
assert reject(r) is None
early = dict(q, energy=-10.773958600851827, energy_error=2.4780177909633494e-12, residual=2.856902894516967e-6)
assert reject(dict(r, quality=early, stop='energy')) == 'residual'
assert reject(dict(r, device='gpu_matvec_cpu_eigh')) == 'wrong_device'
assert reject(dict(r, memory=dict(mem, samples=[]))) == 'missing_telemetry'
assert reject(dict(r, memory=dict(mem, peak_reserved=None))) == 'missing_telemetry'
assert reject(dict(r, memory=dict(mem, components=dict(connectivity=5806338)),
                   config=dict(cfg, table_bytes=5806254))) == 'table_budget'
assert reject(dict(r, config=dict(cfg, pool_bytes=39))) == 'budget_exceeded'
assert reject(dict(r, quality=dict(q, sector_ok=False))) == 'wrong_sector'
assert reject(dict(r, quality=dict(q, residual=float('nan')))) == 'invalid_eigenpair'
assert reject(dict(r, quality=dict(q, energy_error=1e-5))) == 'energy'
assert reject(dict(r, stop='iteration_limit')) == 'incomplete'
assert reject(dict(r, quality=dict(q, residual=1e-7), config=dict(cfg, target=1e-6))) is None
assert reject(dict(r, quality=dict(q, residual=1e-9), config=dict(cfg, target=1e-10))) == 'residual'
assert thermal([[1],[3]], [1], [1,2])['se_mean'] == [1.]
with np.testing.assert_raises(ValueError):
    thermal([[1],[3]], [1], [2,2])
bad = excited(lambda v:v, [1.,1.], [[1.,1.],[0.,0.]])
assert bad['residuals'] == [0.,0.] and bad['gram_error'] == 1.
assert spectral(dict(weights=[1.],poles=[2.],norm2=1.,direct_first_moment=3.,broadened=[1.]), [1.])['first_error'] == 1.
print('test_verified: ok')
