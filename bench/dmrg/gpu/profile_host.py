#!/usr/bin/env python3
"""Where the host part of a sweep goes (problem B, GPU back end): every call into the compiled library and every
numpy SVD is timed by name.   profile_host.py D [out.json]"""
import sys, os, json, time
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np, edc.dmrg.layer as ed, edc.dmrg.gpu as eg

acc = {}


def timed(name, f):
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); acc[name] = acc.get(name, 0.0) + time.perf_counter() - t; acc[name+'#'] = acc.get(name+'#', 0) + 1
        return r
    return g


class Lib:
    def __init__(self, lib):
        self._lib = lib; self._c = {}

    def __getattr__(self, name):
        if name not in self._c:
            self._c[name] = timed('lib.'+name, getattr(self._lib, name))
        return self._c[name]


class Eng(eg.DMRGGPU):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.lib = Lib(self.lib)


np.linalg.svd = timed('numpy.svd', np.linalg.svd); ed.Plan = type('Plan', (ed.Plan,), {}); _init = ed.Plan.__init__
ed.Plan.__init__ = timed('Plan', _init)
D = int(sys.argv[1]); lat = ed.kagome_cylinder(7, 3); model = ed.Model(lat); t0 = time.perf_counter()
E, eng, rows = eg.run(model, D, nup=30, K=0, cls=Eng, log=None); total = time.perf_counter() - t0
svd = sum(r['svd'] for r in rows); env = sum(r['env'] for r in rows)
out = dict(D=D, E=E, total_seconds=total, moves_seconds=svd, environment_seconds=env, calls={k: (round(v, 2) if isinstance(v, float) else v) for k, v in sorted(acc.items())})
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
