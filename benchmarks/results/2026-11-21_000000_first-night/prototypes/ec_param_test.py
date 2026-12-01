#!/usr/bin/env python3
"""Exploratory test (assistant, 2026-11-20): snapshots along the model parameter s2 at zero twist.
N=8 on 6x4, sector [0,0], band given on the command line.  The eigh gauge of the base band does
not depend on s2, so coefficient vectors at different s2 are directly comparable."""
import os, sys, json, time
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
SCRIPTS, BAND, LO, HI, NPTS = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, SCRIPTS)
import phase109e_stage14g_flow as flow
import numpy as np
from scipy.sparse.linalg import eigsh
from phase109a_stage14f_model import block
from phase11_2d_momentum_sectors import split_sectors
import multiprocessing as mp
LX, LY, N, SECTOR = 6, 4, 8, 0
_states = None
def _init():
    global _states
    _states = split_sectors(LX, LY, N)
def _matrix(s2):
    pairs, t = flow.twisted_pair_kernel(LX, LY, s2, BAND, 0.0, 0.0)
    h, herm = block(_states[SECTOR], pairs, t)
    assert herm < 1e-10
    return h
def lowest(s2):
    h = _matrix(s2); n = h.shape[0]
    es, vs = eigsh(h, k=3, which='SA', tol=1e-12, v0=np.ones(n, complex)/np.sqrt(n))
    o = np.argsort(es)
    return es[o], vs[:, o[0]]
def project(args):
    s2, psi = args
    hp = _matrix(s2) @ psi
    return psi.conj().T @ hp, hp.conj().T @ hp
def main():
    t0 = time.time()
    grid = np.linspace(LO, HI, NPTS)
    mid = (grid[:-1]+grid[1:])/2
    pts = list(map(float, grid))+list(map(float, mid))
    with mp.get_context('spawn').Pool(8, initializer=_init) as pool:
        exact = pool.map(lowest, pts)
        E = np.array([r[0][0] for r in exact]); gap = np.array([r[0][1]-r[0][0] for r in exact])
        psi = np.stack([r[1] for r in exact[:NPTS]], axis=1)
        targets = np.stack([r[1] for r in exact], axis=1)
        red = pool.map(project, [(s, psi) for s in pts])
    gram = psi.conj().T @ psi; cross = psi.conj().T @ targets
    sv = np.sqrt(np.clip(np.linalg.eigvalsh(gram)[::-1], 0, None))
    M = np.stack([r[0] for r in red]); Q = np.stack([r[1] for r in red])
    def evaluate(S):
        S = list(S); g = gram[np.ix_(S, S)]; w, u = np.linalg.eigh(g)
        keep = w > 1e-13*w.max(); x = u[:, keep]/np.sqrt(w[keep])
        err, infid, resid = [], [], []
        for j in range(len(pts)):
            hm = x.conj().T @ M[j][np.ix_(S, S)] @ x
            ev, c = np.linalg.eigh((hm+hm.conj().T)/2); coef = x @ c[:, 0]; e = ev[0].real
            h2 = (coef.conj() @ Q[j][np.ix_(S, S)] @ coef).real
            resid.append(np.sqrt(max(h2-e*e, 0.0))); err.append(e-E[j])
            infid.append(max(1-abs(cross[S, j].conj() @ coef)**2, 0.0))
        return np.array(err), np.array(infid), np.array(resid)
    S, table = [NPTS//2], []
    while True:
        err, infid, resid = evaluate(S)
        table.append(dict(n=len(S), added=float(grid[S[-1]]), dE=float(err.max()), infid=float(infid.max()), resid=float(resid.max())))
        if len(S) >= NPTS or resid.max() < 1e-10: break
        cand = [i for i in np.argsort(-resid[:NPTS]) if i not in S]
        if not cand: break
        S.append(int(cand[0]))
    print(json.dumps(dict(band=BAND, range=[LO, HI], npts=NPTS, E0_range=[float(E.min()), float(E.max())],
                          sector_gap_min=float(gap.min()), sector_gap_at=float(pts[int(gap.argmin())]),
                          gaps_on_grid=[round(float(x), 5) for x in gap[:NPTS]],
                          singular_values=(sv/sv[0]).tolist(), greedy=table, seconds=time.time()-t0)))
if __name__ == '__main__':
    main()
