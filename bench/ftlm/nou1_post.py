#!/usr/bin/env python3
"""Thermodynamics from nou1_ftlm.py outputs (dense or FTLM), per site; correlated differences between runs that share
seed and R (jackknife over the vector index r, the same r in both runs).
S = ln Z + <H>/T, C = Var(H)/T^2 (field included in H).  Window W(T1, T2) = S(T2) - S(T1) = int_{T1}^{T2} C/T dT.
Usage as module: thermo(rec, T) -> dict(lnZ, E, C, S) arrays per site (FTLM: also per-vector leave-one-out sets)."""
import json, math, numpy as np

def _levels(rec):
    if rec['kind'] == 'dense':
        E = np.array(rec['eigs']); return [(E, np.ones_like(E))], 1
    return [(np.array(v['theta']), np.array(v['w'])) for v in rec['vectors_data']], rec['R']

def _moments(levels, T, D, keep=None):
    """sums over the vectors in keep: Z, E, E2 with a common shift"""
    allE = np.concatenate([e for e, _ in levels]); e0 = allE.min()
    idx = range(len(levels)) if keep is None else keep
    Z = np.zeros(len(T)); E1 = np.zeros(len(T)); E2 = np.zeros(len(T))
    for r in idx:
        e, w = levels[r]; x = e - e0
        b = np.exp(-np.outer(1.0/T, x))*w
        Z += b.sum(1); E1 += (b*x).sum(1); E2 += (b*x*x).sum(1)
    return Z, E1, E2, e0

def thermo(rec, T):
    T = np.asarray(T, float); N = rec['N']; lv, R = _levels(rec); D = float(rec['D'])
    def one(keep):
        n = len(lv) if keep is None else len(keep)
        Z, E1, E2, e0 = _moments(lv, T, D, keep)
        Zs = Z*(D/n if rec['kind'] == 'ftlm' else 1.0)
        m1 = E1/Z; m2 = E2/Z
        lnZ = np.log(Zs) - e0/T; E = e0 + m1; C = (m2 - m1*m1)/T**2; S = lnZ + E/T
        return np.array([lnZ, E, C, S])/N
    full = one(None)
    jk = None
    if rec['kind'] == 'ftlm' and R > 1:
        jk = np.array([one([q for q in range(R) if q != r]) for r in range(R)])
    return full, jk

def diff(recA, recB, T):
    """A - B per site with jackknife error (needs the same R and seed for a correlated estimate)"""
    fa, ja = thermo(recA, T); fb, jb = thermo(recB, T)
    d = fa - fb
    if ja is None or jb is None:
        return d, np.zeros_like(d)
    assert recA.get('seed') == recB.get('seed') and recA['R'] == recB['R'], 'uncorrelated runs'
    dj = ja - jb; R = len(dj)
    return d, np.sqrt((R - 1)/R*((dj - dj.mean(0))**2).sum(0))

def window(th, T, T1, T2):
    """S(T2) - S(T1) from a thermo array on grid T (S row index 3), linear interpolation in ln T"""
    lt = np.log(T); return np.interp(math.log(T2), lt, th[3]) - np.interp(math.log(T1), lt, th[3])
