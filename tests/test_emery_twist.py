#!/usr/bin/env python3
"""Twisted Emery model: sector-resolved free bands, gauge and kernel checks (CPU or GPU)."""
import math
from itertools import product
from unittest.mock import patch
import numpy as np
from edc.lattice.clusters import LatticeCluster
from edc.hubbard import emery as em, sym as hs

TW = (0.37*math.pi, 0.61*math.pi)
PAR = dict(tpd=1.0, tpp=0.5, tpp2=0.15, Ud=0.0, Up=0.0, Delta_pd=3.0)


def key(k):
    return tuple(int(round((x % (2*math.pi))*1e8)) % int(round(2*math.pi*1e8)) for x in k)


def same_k(a, b):
    return all(abs((x-y+math.pi) % (2*math.pi)-math.pi) < 1e-8 for x, y in zip(a, b))


def engine(cl, k, nu, nd, twist, device='cpu', **par):
    return hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep='X0', point_ops=['E'], stored=False,
                         device=device, **em.emery_model(cl, twist=twist, **par))


def dense(e):
    dt = np.float64 if e.real else np.complex128
    xp = e.xp
    h = np.empty((e.dim, e.dim), dtype=dt)
    for i in range(e.dim):
        x = xp.zeros(e.dim, dtype=dt); x[i] = 1
        y = e.matvec(x, xp.empty_like(x))
        h[:, i] = y if xp is np else xp.asnumpy(y)
    assert np.max(np.abs(h-h.conj().T)) < 1e-12
    return h


def bands(p, par):
    x, y = p; sx, sy = math.sin(x/2), math.sin(y/2)
    t, q, r, d = par['tpd'], par['tpp'], par['tpp2'], par['Delta_pd']
    h = np.array([[0, -2j*t*sx, 2j*t*sy],
                  [2j*t*sx, d-2*r*math.cos(x), 4*q*sx*sy],
                  [-2j*t*sy, 4*q*sx*sy, d-2*r*math.cos(y)]], complex)
    return np.linalg.eigvalsh(h)


for periods in [((2, 0), (0, 2)), ((2, 2), (-2, 2))]:
    cl = LatticeCluster('cuo2', *periods)
    if periods == ((2, 0), (0, 2)):
        for a0, b0, _, kind, d in em.physical_hoppings(cl, 1.0, 0.5, 0.15, _displacements=True):
            old = em._min_image(cl, cl.cartesian(a0)-cl.cartesian(b0))
            assert np.allclose(old, cl.cart @ np.asarray(d), atol=1e-14), (a0, b0, kind, old, d)
        print('T5 constructed vs old minimal images pass', flush=True)
    momenta = cl.momenta()
    a = np.linalg.solve((cl.cart @ cl.M.astype(float)).T, TW)
    single = [(k, e) for k in momenta for e in bands(np.asarray(k)+math.pi-a, PAR)]
    for nu, nd in [(1, 0), (1, 1)]:
        for k in momenta:
            eng = engine(cl, k, nu, nd, TW, **PAR)
            observed = np.linalg.eigvalsh(dense(eng))
            if nd:
                reference = sorted(e+f for (q, e), (r, f) in product(single, repeat=2)
                                   if same_k(np.asarray(q)+r, k))
            else:
                reference = sorted(e for q, e in single if same_k(q, k))
            assert len(observed) == len(reference), (periods, nu, nd, k, len(observed), len(reference))
            err = np.max(np.abs(observed-reference))
            assert err <= 1e-12, (periods, nu, nd, k, err)
            expected = (np.asarray(k)-(nu+nd)*a+((nu+nd) % 2)*math.pi) % (2*math.pi)
            assert same_k(eng.K_phys, expected), (eng.K_phys, expected)
        print('T3/T5', periods, (nu, nd), 'all k sectors free bands pass', flush=True)

    # At zero twist, complex couplings force the complex kernel without changing H.
    real = em.emery_model(cl, **PAR)
    original_model = hs._model
    def force_complex(*args, **kwargs):
        result = original_model(*args, **kwargs)
        result['cplx'] = True
        return result
    for nu, nd in [(1, 0), (1, 1)]:
        k = momenta[0]
        er = hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep='X0', point_ops=['E'], stored=False, **real)
        with patch.object(hs, '_model', force_complex):
            ec = hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep='X0', point_ops=['E'], stored=False, **real)
        assert not ec.real
        delta = np.max(np.abs(dense(er)-dense(ec)))
        assert delta <= 1e-12, delta
    print('T2', periods, 'zero-twist real vs complex kernel pass', flush=True)

cl = LatticeCluster('cuo2', (2, 2), (-2, 2))
tw = (2*math.pi, 2*math.pi)
model = em.emery_model(cl, twist=tw, **PAR)
e = hs.HubbardSym(cl, nup=1, ndn=0, irrep='X0', stored=False, **model)
old = [name for name in cl.point_ops() if np.allclose((cl.ops[name] @ e.A-e.A)/(2*math.pi),
                                                       np.round((cl.ops[name] @ e.A-e.A)/(2*math.pi)))]
removed = [name for name in old if name not in e.ops]
assert any(np.array_equal(cl.ops[name], -np.eye(2)) for name in removed), (e.A, old, e.ops)
assert any(round(np.linalg.det(cl.ops[name])) == -1 for name in removed), (e.A, old, e.ops)
for k in cl.momenta():
    for nu, nd in [(1, 0), (1, 1)]:
        twisted = engine(cl, k, nu, nd, tw, **PAR)
        k0 = next(q for q in cl.momenta() if same_k(q, np.asarray(k)-(nu+nd)*e.A))
        zero = engine(cl, k0, nu, nd, (0, 0), **PAR)
        err = np.max(np.abs(np.linalg.eigvalsh(dense(twisted))-np.linalg.eigvalsh(dense(zero))))
        assert err <= 1e-12, (k, k0, nu, nd, err)
print('T4 stabilizer and gauge equivalence pass', e.A, old, e.ops, flush=True)

real_tw = (4*math.pi, 4*math.pi)
real_model = em.emery_model(cl, twist=real_tw, **PAR)
real_twisted = hs.HubbardSym(cl, nup=1, ndn=0, irrep='X0', stored=False, **real_model)
assert not real_twisted._cplx and real_twisted.twist is not None
assert len(real_twisted.ops) < len(cl.point_ops()), (real_twisted.A, real_twisted.ops)
real_block = engine(cl, (0., 0.), 1, 0, real_tw, **PAR)
k0 = next(q for q in cl.momenta() if same_k(q, -real_twisted.A))
zero_block = engine(cl, k0, 1, 0, (0, 0), **PAR)
assert np.max(np.abs(np.linalg.eigvalsh(dense(real_block))-np.linalg.eigvalsh(dense(zero_block)))) <= 1e-12
bad_bonds = {name: dict(bonds) for name, bonds in real_model['bonds'].items()}
pair = next(iter(bad_bonds['T_pd']))
bad_bonds['T_pd'][pair] *= 2
try:
    real_twisted.retune(bonds=bad_bonds)
    raise AssertionError('retune accepted non-invariant real hopping')
except ValueError:
    pass
print('T4 real-phase twist and retune invariant pass', real_twisted.A, real_twisted.ops, flush=True)

for tw in [(0.37*math.pi, 0.37*math.pi), TW]:
    m = em.emery_model(cl, twist=tw, **PAR)
    dim = 0
    for k, ir, fl, pops, mult in hs.sectors(cl, 2, 1, twist=tw, bonds=m['bonds']):
        e = hs.HubbardSym(cl, nup=2, ndn=1, k=k, irrep=ir, flip=fl, point_ops=pops, stored=False, **m)
        dim += mult*e.dim
    assert dim == math.comb(cl.N, 2)*cl.N, (tw, dim)
    print('T4 sectors dimension pass', tw, dim, flush=True)

interacting = dict(PAR, Ud=8.0, Up=3.0, Vpd=0.2)
for tp2 in (0.0, 0.15):
    eng = engine(cl, cl.momenta()[0], 2, 2, TW, **dict(interacting, tpp2=tp2))
    rng = np.random.default_rng(17)
    psi = rng.normal(size=eng.dim)+1j*rng.normal(size=eng.dim)
    terms = eng.term_expectations(psi)
    assert abs(terms['sum']-terms['H']) <= 1e-12*max(1, abs(terms['H'])), terms
    print('T6 complex term sum pass', tp2, terms, flush=True)

k = cl.momenta()[0]
spin32 = engine(cl, k, 3, 0, TW, **interacting)
spin12 = engine(cl, k, 2, 1, TW, **interacting)
e32 = np.linalg.eigvalsh(dense(spin32))[0]
e12 = np.linalg.eigvalsh(dense(spin12))
err = np.min(np.abs(e12-e32))
assert err <= 1e-10, (e32, err)
print('T7 SU(2) spin sectors pass', e32, err, flush=True)

