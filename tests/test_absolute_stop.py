"""Projected thresholds are in absolute energy units. Check true residual on replay."""
import numpy as np
from edc.hubbard.sym import lanczos, ground_state_vector


class Diagonal:
    xp = np
    dim = 80
    real = True
    energies = np.linspace(1000., 1002., dim)

    def matvec(self, v, out, accumulate=False):
        if not accumulate:
            out.fill(0.)
        out += self.energies*v


engine = Diagonal()
for opts in (dict(residual_atol=0.), dict(residual_atol=-1.), dict(residual_atol=np.nan),
             dict(residual_atol=np.inf), dict(residual_atol=1e-8, nev=2)):
    try:
        lanczos(engine, **opts)
    except ValueError:
        continue
    raise AssertionError(opts)
steps = []
for kw in (dict(rtol=1e-9), dict(residual_atol=1e-9)):
    trace = []
    E, n, _ = lanczos(engine, small=0, stable=1, iteration_times=trace, **kw)
    x, _, _ = ground_state_vector(engine, refine=0)
    r = np.linalg.norm((engine.energies-E)*x)
    assert np.isfinite(trace).all() and min(trace) >= 0 and len(trace) == n
    assert abs(E-1000.) < 1e-9
    steps.append(n)
    print(kw, n, r)
    if 'residual_atol' in kw:
        assert r < 1e-8
assert steps[1] > steps[0]
