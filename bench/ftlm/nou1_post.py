#!/usr/bin/env python3
"""Thermodynamics from nou1_ftlm.py outputs (dense or FTLM), per site; correlated differences between runs that share
seed and R (jackknife over the vector index r, the same r in both runs).
S = ln Z + <H>/T, C = Var(H)/T^2 (field included in H).  Window W(T1, T2) = S(T2) - S(T1) = int_{T1}^{T2} C/T dT.
Usage as module: thermo(rec, T) -> dict(lnZ, E, C, S) arrays per site (FTLM: also per-vector leave-one-out sets).
Symmetry-block runs (nou1_ftlm.py --sym; records with Dg): vector r of a group (block, N_up sector) has weight
mult Dg / Rg; leaving out index r removes vector r of every group and reweights the rest.  magnet(rec, T): <M>/N,
<M^2>/N and chi = (<M^2> - <M>^2) / (N T) from the amplitudes aM, aM2 (dense block records: m1, m2 per level).
merge(recs): one record from the parts of a run split with --blocks."""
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

def _vectors(rec):
    """block records: per vector (levels, weights, aM, aM2, group, r, mult Dg); dense block records: one vector"""
    if rec['kind'] == 'dense':
        bd = rec['blocks_data']; E = np.concatenate([b['eigs'] for b in bd]); m = np.concatenate([np.full(len(b['eigs']), float(b['mult'])) for b in bd])
        return [(E, m, m*np.concatenate([b['m1'] for b in bd]), m*np.concatenate([b['m2'] for b in bd]), 0, 0, 1.0)]
    return [(np.array(v['theta']), np.array(v['w']), np.array(v.get('aM', v['w'])), np.array(v.get('aM2', v['w'])),
             (v['block'], v.get('nsel', -1)), v['r'], float(v['mult'])*float(v['Dg'])) for v in rec['vectors_data']]

def _sums(vecs, T, drop=None):
    """Z, <E>, <E^2>, <M>, <M^2> sums (common shift e0) over the vectors, leaving out index r = drop"""
    e0 = min(v[0].min() for v in vecs); n = {}
    for v in vecs:
        if v[5] != drop:
            n[v[4]] = n.get(v[4], 0) + 1
    S = np.zeros((5, len(T)))
    for e, w, m1, m2, g, r, D in vecs:
        if r == drop:
            continue
        x = e - e0; b = np.exp(-np.outer(1.0/T, x))*(D/n[g])
        S += np.array([b @ w, b @ (w*x), b @ (w*x*x), b @ m1, b @ m2])
    return S, e0

def _general(rec, T, f):
    vecs = _vectors(rec); full = f(*_sums(vecs, T), T)
    rs = sorted({v[5] for v in vecs}) if rec['kind'] == 'ftlm' else []
    jk = np.array([f(*_sums(vecs, T, r), T) for r in rs]) if len(rs) > 1 else None
    return full, jk

def _thermo_rows(N):
    def f(S, e0, T):
        Z, E1, E2 = S[0], S[1], S[2]; m1 = E1/Z; m2 = E2/Z
        lnZ = np.log(Z) - e0/T; E = e0 + m1; C = (m2 - m1*m1)/T**2
        return np.array([lnZ, E, C, lnZ + E/T])/N
    return f

def magnet(rec, T):
    """(<M>/N, <M^2>/N, chi per site) with the jackknife sets, as thermo"""
    T = np.asarray(T, float); N = rec['N']
    def f(S, e0, T):
        M1 = S[3]/S[0]; M2 = S[4]/S[0]
        return np.array([M1/N, M2/N, (M2 - M1*M1)/(N*T)])
    if 'Dg' not in (rec.get('vectors_data') or [{}])[0] and 'blocks_data' not in rec:   # full-space run (nou1_obs records)
        rec = dict(rec, kind=rec['kind'], vectors_data=[dict(v, block=0, r=i, mult=1, Dg=rec['D']) for i, v in enumerate(rec['vectors_data'])])
    return _general(rec, T, f)

def merge(recs):
    """one record from parts of the same run (--blocks): vectors and blocks concatenated"""
    out = dict(recs[0]); key = 'blocks_data' if out['kind'] == 'dense' else 'vectors_data'
    out[key] = [v for r in recs for v in r[key]]; out['blocks'] = [b for r in recs for b in r['blocks']]
    seen = sorted(b['block'] for b in out['blocks']); out['complete'] = seen == list(range(out['nblocks']))
    return out

def thermo(rec, T):
    if 'blocks_data' in rec or 'Dg' in (rec.get('vectors_data') or [{}])[0]:
        return _general(rec, np.asarray(T, float), _thermo_rows(rec['N']))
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
    assert len(ja) == len(jb), 'uncorrelated runs'
    dj = ja - jb; R = len(dj)
    return d, np.sqrt((R - 1)/R*((dj - dj.mean(0))**2).sum(0))

def window(th, T, T1, T2):
    """S(T2) - S(T1) from a thermo array on grid T (S row index 3), linear interpolation in ln T"""
    lt = np.log(T); return np.interp(math.log(T2), lt, th[3]) - np.interp(math.log(T1), lt, th[3])
