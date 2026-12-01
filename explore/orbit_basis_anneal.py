#!/usr/bin/env python3
"""Route A, search 7b: how sparse can H be in a basis of symmetrised valence-bond states of one sector?
Runs orbit_basis_sector.py's construction (length order), keeps every examined orbit vector as a candidate pool, then
anneals over bases (exchange one basis orbit for a pool orbit; always a valid pivot) with the number of non-zeros of the
expanded Hamiltonian as objective.
Usage: orbit_basis_anneal.py <kind|square> <A1x,A1y,A2x,A2y> <moves> [seed]"""
import sys, os, json, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
moves_total = int(sys.argv[3]); seed_ = int(sys.argv[4]) if len(sys.argv) > 4 else 1
argv = [sys.argv[0], sys.argv[1], sys.argv[2], 'length']
src = open(os.path.join(here, 'orbit_basis_sector.py')).read()
# keep the candidate pool: every examined orbit with a non-zero vector
src = src.replace("    if nv > 1e-9:\n        v /= nv; nb = len(basis)", "    if nv > 1e-9:\n        v /= nv; nb = len(basis); POOL.append(v)")
assert 'POOL.append' in src
sys.argv = argv; POOL = []
g = dict(POOL=POOL, __name__='__main__', __file__=os.path.join(here, 'orbit_basis_sector.py'))
exec(compile(src, 'orbit_basis_sector.py', 'exec'), g)
Hs, dG, nrep, basis = g['Hs'], g['dG'], g['nrep'], g['basis']
P = np.stack(POOL, axis=1); npool = P.shape[1]
start = []
for (_, _, v) in basis:
    start.append(int(np.argmax(np.abs(P.T @ v) > 1-1e-9)))
rng = np.random.default_rng(seed_)
HP = Hs @ P

def evaluate(idx):
    B = P[:, idx]
    Binv = np.linalg.pinv(B, rcond=1e-10)
    C = Binv @ HP[:, idx]
    return int((np.abs(C) > 1e-8).sum()), Binv

cur = list(start); inb = np.zeros(npool, bool); inb[cur] = True
s_cur, Binv = evaluate(cur); s0 = s_cur; best = s_cur; best_idx = list(cur); t0 = time.time(); acc = 0
T0, T1 = 0.004*s0, 0.0002*s0
for mv in range(moves_total):
    T = T0*(T1/T0)**(mv/max(1, moves_total-1))
    c = int(rng.integers(npool))
    if inb[c]:
        continue
    x = Binv @ P[:, c]
    ok = np.nonzero(np.abs(x) > 1e-3)[0]
    if len(ok) == 0:
        continue
    k = int(rng.choice(ok))
    new = list(cur); old = new[k]; new[k] = c
    s_new, Binv_new = evaluate(new)
    if s_new <= s_cur or rng.random() < np.exp(-(s_new-s_cur)/T):
        cur, s_cur, Binv = new, s_new, Binv_new; inb[old] = False; inb[c] = True; acc += 1
        if s_cur < best:
            best, best_idx = s_cur, list(cur)
    if mv % 500 == 0:
        print(f'# move {mv} T {T:.1f} current {s_cur} best {best} accepted {acc} {time.time()-t0:.0f} s', file=sys.stderr, flush=True)
B = P[:, best_idx]; C = np.linalg.pinv(B, rcond=1e-10) @ HP[:, best_idx]; C[np.abs(C) < 1e-8] = 0
nz = (C != 0).sum(axis=0)
print(json.dumps(dict(kind=sys.argv[1], N=g['N'], pool=npool, dim=dG, moves=moves_total, accepted=acc, start_nnz=s0, best_nnz=best,
                      start_fill=s0/dG**2, best_fill=best/dG**2, best_per_column_mean=float(nz.mean()), best_per_column_min=int(nz.min()),
                      best_per_column_max=int(nz.max()), cond=float(np.linalg.cond(B)), E0=float(np.sort(np.linalg.eigvals(C).real)[0]),
                      sz_flip_nnz=float(Hs.nnz/2), seconds=time.time()-t0)), flush=True)
