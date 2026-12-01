#!/usr/bin/env python3
"""Exploratory feasibility test v2 (assistant, 2026-11-20): how many twist snapshots span the
ground state of one momentum sector over the whole twist torus, AFTER aligning the
single-particle gauge to a reference twist?  N=8 on 6x4, frozen project functions only.

v1 used the raw eigh gauge of the Bloch spinors and found the snapshots mutually near-orthogonal;
that measured the gauge, not the physics.  Here each orbital at twist theta is re-phased so that
<u_k(ref)|u_k(theta)> is real positive; coefficient vectors transform by the diagonal unitary
D_I = exp(i sum_{k in I} phi_k).

Usage: python ec_twist_test2.py <scripts_dir> <s2> <band> [workers]
"""
import os, sys, json, time
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
SCRIPTS, S2, BAND = sys.argv[1], float(sys.argv[2]), sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
sys.path.insert(0, SCRIPTS)
import phase109e_stage14g_flow as flow  # frozen: pins BLAS threads to 1 before NumPy
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
from phase109a_stage14f_model import block
from phase11_2d_momentum_sectors import split_sectors
import multiprocessing as mp

LX, LY, N = 6, 4, 8
MESH = 6
REF = (np.pi, np.pi)
_states = None
_uref = None


def _init():
    global _states, _uref
    _states = split_sectors(LX, LY, N)
    _uref = flow.twisted_bloch(LX, LY, S2, BAND, *REF)


def _matrix(sector, tx, ty):
    pairs, t = flow.twisted_pair_kernel(LX, LY, S2, BAND, tx, ty)
    h, herm = block(_states[sector], pairs, t)
    assert herm < 1e-10
    return h


def _gauge(sector, tx, ty):
    """Diagonal unitary D(theta) taking raw coefficients to the reference-aligned gauge."""
    u = flow.twisted_bloch(LX, LY, S2, BAND, tx, ty)
    ov = np.sum(_uref.conj()*u, axis=1)
    mag = abs(ov)/(np.linalg.norm(_uref, axis=1)*np.linalg.norm(u, axis=1))
    phi = np.angle(ov)
    st = np.asarray(_states[sector]).astype(np.int64)
    tot = np.zeros(len(st))
    for k in range(LX*LY):
        tot += phi[k]*((st >> k) & 1)
    return np.exp(1j*tot), float(mag.min())


def lowest(args):
    """Exact lowest k levels of one sector at one twist; vectors returned in the aligned gauge."""
    sector, tx, ty, k, v0_aligned = args
    h = _matrix(sector, tx, ty)
    d, mag = _gauge(sector, tx, ty)
    n = h.shape[0]
    count = [0]
    def mv(x):
        count[0] += 1
        return h @ x
    op = LinearOperator(h.shape, matvec=mv, dtype=complex)
    v0 = np.ones(n, complex)/np.sqrt(n) if v0_aligned is None else d.conj()*v0_aligned
    es, vs = eigsh(op, k=k, which='SA', tol=1e-12, v0=v0)
    o = np.argsort(es)
    return sector, tx, ty, es[o], d[:, None]*vs[:, o], count[0], n, int(h.nnz), mag


def project(args):
    """Rebuild H(theta); return Psi^dag H Psi and (H Psi)^dag (H Psi) for aligned snapshots Psi."""
    sector, tx, ty, psi_aligned = args
    h = _matrix(sector, tx, ty)
    d, _ = _gauge(sector, tx, ty)
    raw = d.conj()[:, None]*psi_aligned
    hp = h @ raw
    return tx, ty, raw.conj().T @ hp, hp.conj().T @ hp


def main():
    t0 = time.time()
    out = dict(size=[LX, LY], particles=N, s2=S2, band=BAND, mesh=MESH, reference_twist=list(REF))
    with mp.get_context('spawn').Pool(WORKERS, initializer=_init) as pool:
        _init()
        sectors = sorted(_states)
        rows = pool.map(lowest, [(s, 0.0, 0.0, 3, None) for s in sectors])
        pooled = sorted((float(e), s, j) for s, _, _, es, *_ in rows for j, e in enumerate(es))
        out['zero_twist_lowest6'] = [dict(energy=e, sector=[s//LY, s % LY], index=j) for e, s, j in pooled[:6]]
        out['spread'] = pooled[2][0]-pooled[0][0]
        out['gap'] = pooled[3][0]-pooled[2][0]
        s0 = pooled[0][1]
        out['tracked_sector'] = [s0//LY, s0 % LY]
        out['dimension'] = int(len(_states[s0]))
        ang = 2*np.pi*np.arange(MESH)/MESH
        mesh = [(float(x), float(y)) for x in ang for y in ang]
        off = [(float(x+np.pi/MESH), float(y+np.pi/MESH)) for x in ang for y in ang]
        exact = pool.map(lowest, [(s0, x, y, 2, None) for x, y in mesh+off])
        nm = len(mesh)
        out['nnz'] = exact[0][7]
        out['matvecs_cold_median'] = float(np.median([r[5] for r in exact[:nm]]))
        out['min_orbital_overlap_with_reference'] = float(min(r[8] for r in exact))
        E = np.array([r[3][0] for r in exact])
        E1 = np.array([r[3][1] for r in exact])
        out['sector_gap_min'] = float((E1-E).min())
        out['E0_range'] = [float(E.min()), float(E.max())]
        psi = np.stack([r[4][:, 0] for r in exact[:nm]], axis=1)
        targets = np.stack([r[4][:, 0] for r in exact], axis=1)
        gram = psi.conj().T @ psi
        sv = np.sqrt(np.clip(np.linalg.eigvalsh(gram)[::-1], 0, None))
        out['snapshot_singular_values'] = (sv/sv[0]).tolist()
        nb = [abs(gram[i*MESH+j, i*MESH+(j+1) % MESH]) for i in range(MESH) for j in range(MESH-1)]
        nb += [abs(gram[i*MESH+j, ((i+1) % MESH)*MESH+j]) for i in range(MESH-1) for j in range(MESH)]
        out['neighbour_overlap_min_median'] = [float(min(nb)), float(np.median(nb))]
        cross = psi.conj().T @ targets
        red = pool.map(project, [(s0, x, y, psi) for x, y in mesh+off])
        # warm start: ARPACK started from the aligned ground state of the previous mesh point
        warm = pool.map(lowest, [(s0, *mesh[j], 2, psi[:, j-1]) for j in range(1, nm)])
        out['matvecs_warm_neighbour_median'] = float(np.median([r[5] for r in warm]))
        out['warm_energy_max_diff'] = float(max(abs(r[3][0]-E[j]) for j, r in zip(range(1, nm), warm)))
    M = np.stack([r[2] for r in red])
    Q = np.stack([r[3] for r in red])

    def evaluate(S):
        S = list(S)
        g = gram[np.ix_(S, S)]
        w, u = np.linalg.eigh(g)
        keep = w > 1e-13*w.max()
        x = u[:, keep]/np.sqrt(w[keep])
        err, infid, resid = [], [], []
        for j in range(len(red)):
            hm = x.conj().T @ M[j][np.ix_(S, S)] @ x
            ev, c = np.linalg.eigh((hm+hm.conj().T)/2)
            coef = x @ c[:, 0]
            e = ev[0].real
            h2 = (coef.conj() @ Q[j][np.ix_(S, S)] @ coef).real
            resid.append(np.sqrt(max(h2-e*e, 0.0)))
            err.append(e-E[j])
            infid.append(max(1-abs(cross[S, j].conj() @ coef)**2, 0.0))
        return np.array(err), np.array(infid), np.array(resid), int(keep.sum())

    S, table = [nm//2+MESH//2], []          # start at the mesh point nearest the reference twist
    while True:
        err, infid, resid, rank = evaluate(S)
        table.append(dict(snapshots=len(S), rank=rank, added=list(mesh[S[-1]]),
                          max_energy_error_all=float(err.max()),
                          max_infidelity_all=float(infid.max()),
                          max_energy_error_offmesh=float(err[nm:].max()),
                          max_infidelity_offmesh=float(infid[nm:].max()),
                          max_residual_all=float(resid.max())))
        if len(S) >= nm or resid.max() < 1e-9:
            break
        cand = [i for i in np.argsort(-resid[:nm]) if i not in S]
        if not cand:
            break
        S.append(int(cand[0]))
    out['greedy'] = table
    fixed = {}
    for name, step in (('2x2', 3), ('3x3', 2), ('6x6', 1)):
        idx = [i*MESH+j for i in range(0, MESH, step) for j in range(0, MESH, step)]
        err, infid, resid, rank = evaluate(idx)
        fixed[name] = dict(snapshots=len(idx), rank=rank,
                           max_energy_error_offmesh=float(err[nm:].max()),
                           max_infidelity_offmesh=float(infid[nm:].max()),
                           max_residual_offmesh=float(resid[nm:].max()))
    out['fixed_submeshes'] = fixed
    out['seconds'] = time.time()-t0
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
