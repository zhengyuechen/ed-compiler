#!/usr/bin/env python3
"""CLI `model hubbard`: the JSON records every model parameter (defaults included: t, tp, tn, tnp, tpp, tnpp, V, Vud, tc, U,
twist in units of pi) with the values of the input; with twist= every block of `sector ... all` reports its point operations
and K_phys, the blocks cover the whole space, and the lowest level equals that of the Python API.
Usage: test_cli_hubbard.py"""
import math
import numpy as np
import edc.cli as cli
import edc.lattice.square as el
import edc.hubbard.sym as hs

KEYS = ('t', 'tp', 'tn', 'tnp', 'tpp', 'tnpp', 'V', 'Vud', 'tc', 'U', 'twist')
SRC = 'lattice square a1=2,2 a2=-2,2\nmodel hubbard {m}\nsector Nup=2 Ndn=2 {s}\nsolve device=cpu\n'
cases = [('t=1 U=8', dict(t=1.0, tp=0.0, tn=0.0, tnp=0.0, tpp=0.0, tnpp=0.0, V=0.0, Vud=0.0, tc=0.0, U=8.0, twist=[0.0, 0.0])),
         ('t=0.9 U=12.93 tp=0.07 tpp=-0.05 tn=0.54 tnp=0.05 tnpp=-0.07 Vud=0.09 tc=0.09',
          dict(t=0.9, tp=0.07, tn=0.54, tnp=0.05, tpp=-0.05, tnpp=-0.07, V=0.0, Vud=0.09, tc=0.09, U=12.93, twist=[0.0, 0.0])),
         ('t=1 U=8 V=0.3 twist=0.25,-0.5', dict(t=1.0, tp=0.0, tn=0.0, tnp=0.0, tpp=0.0, tnpp=0.0, V=0.3, Vud=0.0, tc=0.0, U=8.0,
                                                 twist=[0.25, -0.5]))]
for m, want in cases:
    for s in ('k=0,0 irrep=A1 flip=1', 'all'):
        r = cli.run(cli.parse(SRC.format(m=m, s=s)))
        got = {k: r[k] for k in KEYS}
        assert got == want, (m, s, got)
        assert r['Nup'] == 2 and r['Ndn'] == 2
        if s == 'all':
            assert r['sum_mult_dim'] == r['full_dim'], (r['sum_mult_dim'], r['full_dim'])
            if 'twist=' in m:
                assert all('K_phys_over_pi' in b and 'point_ops' in b for b in r['sectors'])
                cl = el.Cluster((2, 2), (-2, 2)); tw = (0.25*math.pi, -0.5*math.pi)
                best = min(b['E'] for b in r['sectors'] if b['E'] is not None)
                ref = []
                for k, ir, fl, pops, mult in hs.sectors(cl, 2, 2, twist=tw):
                    e = hs.HubbardSym(cl, nup=2, ndn=2, k=k, irrep=ir, flip=fl, point_ops=pops, **hs.hubbard_model(cl, t=1.0, U=8.0, V=0.3, twist=tw))
                    if e.dim:
                        ref.append(e.ground_energy(tol=1e-13)[0])
                assert abs(best-min(ref)) < 1e-10, (best, min(ref))
                print(f'twist=0.25,-0.5: {len(r["sectors"])} blocks, stabiliser {r["stabilizer"]}, lowest level {best:+.12f} = API {min(ref):+.12f}')
    print(f'model hubbard {m}: JSON parameters {want}')
print('test_cli_hubbard: all checks passed')
