#!/usr/bin/env python3
"""Probe start states of su2ed: a site-spin pattern applied to a vector of one (S, K) sector, result in (S + 1, K + q).

Probe  O = sum_i c_i S^z_i,  c_i = c_a exp(-i q.r_i) / sqrt(Nc)  for site i = (sublattice a, cell R), r_i = R + delta_a,
so sum_i |c_i|^2 = sum_a |c_a|^2.  S^z is the q = 0 component of the rank-1 site spin; for a singlet |0> the weights
|<n, S=1, M=0| S^z |0>|^2 equal |<n, S=1, M=1| T_{+1} |0>|^2 (both 3j factors are 1/sqrt3), so the start vector is built
in the stored highest weights (M = S) with the component T_{+1} = -S^+/sqrt2 (the same coupling routine as wcoup).

On part a the operator sum_R exp(-i q.R) s_{a,R} adds q to the part momentum with the factor Nc A_{k+q,k}.  The stored
basis carries the phases phi_a(k) of su2ed_proto (state exp(i phi_a(k)) |k>, phi computed from the reduced momentum), so
the block factor is
    c_a sqrt(Nc) exp(-i q.delta_a - i phi_a(k') + i phi_a(k)) A^(a)[t_a, t_a'][k', k] x <out| T^1_{+1}(a) |in>,
k' = k + q reduced (the phase is +-1 times exp(... ) of the pattern; it is not 1: phi is not periodic in k when delta_a
has half-integer components, so k + q wrapping around gives a sign), unit reduced tensor, coupled states.
This is the host form (loops over blocks, numpy); kagome 12 is checked against the full Hilbert space (check_probe.py)."""
import functools
import numpy as np
import su2ed_proto as S


@functools.lru_cache(maxsize=None)
def wsingle(a, out, inn, tSo, tSi):
    """<out (t0 t1 t2 t12; S_o, M = S_o)| T^1_q(a) |inn (...; S_i, M = S_i)> for a unit reduced tensor on part a,
    q = (tSo - tSi)/2 (doubled spins; out, inn = (t0, t1, t2, t12))."""
    q2 = tSo - tSi
    if abs(q2) > 2:
        return 0.0
    for b in range(3):
        if b != a and out[b] != inn[b]:
            return 0.0
    vo, vi = S.coupled(*out, tSo), S.coupled(*inn, tSi)
    x = np.moveaxis(np.tensordot(S.unit_tensor(out[a], inn[a], q2), vi, axes=([1], [a])), 0, a)
    return float(np.sum(vo * x))


def site_probe(Ein, Eout, ca, q, x):
    """y = O x (Eout vector, complex unless every factor is real) for the pattern ca (3 sublattice coefficients) at part
    momentum index q; Ein, Eout: KagomeSU2 of the same part, Eout.tS = Ein.tS + 2, Eout.K = Ein.K + q."""
    P = Ein.part
    assert Eout.part is P and Eout.tS == Ein.tS + 2 and Eout.K == P.add[Ein.K, q]
    ca = np.asarray(ca, complex)
    y = np.zeros(Eout.dim, complex)
    sq = np.sqrt(P.n)
    kq = P.ks[q]
    qd = [float(kq[0] * float(d[0]) + kq[1] * float(d[1])) for d in Ein.cl.basis]
    phi = np.asarray(Ein.phi)
    for lab, sh, o in Ein.blocks:
        X = x[o:o + sh[0] * sh[1] * sh[2]].reshape(sh)
        tin = tuple(lab[b][0] for b in range(3))
        for a in range(3):
            if ca[a] == 0:
                continue
            ta_, ka_ = lab[a]
            ka = P.add[ka_, q]
            Aa = Ein.Apart[a]
            for ta in (ta_ - 2, ta_, ta_ + 2):
                if (ta, ta_) not in Aa:
                    continue
                Ablk = Aa[ta, ta_][P.kslice[ta][ka], P.kslice[ta_][ka_]]
                if Ablk.size == 0:
                    continue
                Y = None
                out = list(lab[:3]); out[a] = (ta, ka)
                tout = list(tin); tout[a] = ta
                for t12 in S.couplings(*tout, Eout.tS):
                    j = Eout.index.get(tuple(out) + (t12,))
                    if j is None:
                        continue
                    w = wsingle(a, tuple(tout) + (t12,), tin + (lab[3],), Eout.tS, Ein.tS)
                    if w == 0.0:
                        continue
                    if Y is None:
                        Y = np.moveaxis(np.tensordot(Ablk, X, axes=([1], [a])), 0, a)
                    _, sh2, o2 = Eout.blocks[j]
                    ph = np.exp(1j * (-qd[a] - phi[a][ka] + phi[a][ka_]))
                    y[o2:o2 + Y.size] += (ca[a] * sq * w * ph) * Y.reshape(-1)
    return y
