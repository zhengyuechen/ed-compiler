#!/usr/bin/env python3
"""Kagome 48 (torus [[4,0],[0,4]]) Gamma S=0 X0 ground state with su2ed_distsym on one node.

Same Lanczos as SU2DistSym.lanczos2 (two vectors, start H r, stop when the lowest Ritz value changes by < tol between
steps), with every step logged: alpha, beta, Ritz value, step time.  The coefficients are rewritten to OUT.json every
10 steps and at the end, so the run is reproducible from them.  Before the Lanczos run: setup times, plan memory, the
home split, and the timing of three products by phase and card.

    python run_48gs.py OUT.json [cards=4] [chunks=8x4x4] [tol=1e-12] [maxit=500]"""
import sys, os, time, json
import numpy as np
import cupy as cp

sys.path.insert(0, os.path.join(os.getcwd(), 'explore', 'su2ed'))
import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_distsym as DS

out = sys.argv[1]
P = int(sys.argv[2]) if len(sys.argv) > 2 else 4
nK, nO, nI = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '8x4x4').split('x')]
tol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-12
maxit = int(sys.argv[5]) if len(sys.argv) > 5 else 500
A1, A2, St, irr = (4, 0), (0, 4), 0, 'X0'


def pool_gb():
    r = []
    for d in range(P):
        with cp.cuda.Device(d):
            free, tot = cp.cuda.runtime.memGetInfo()
            r.append(dict(dev=d, pool_used_GB=round(cp.get_default_memory_pool().used_bytes() / 1e9, 3),
                          pool_total_GB=round(cp.get_default_memory_pool().total_bytes() / 1e9, 3),
                          device_used_GB=round((tot - free) / 1e9, 3)))
    return r


rec = dict(cluster=[list(A1), list(A2)], S=St, K='G', irrep=irr, cards=P, chunks=[nK, nO, nI], tol=tol, maxit=maxit,
           env={k: v for k, v in os.environ.items() if k.startswith('SU2ED_')})
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
rec['host_basis_s'] = round(time.time() - t0, 1)
t1 = time.time()
M = DS.SU2DistSym(A1, A2, Pp.zero, St, irr, devices=list(range(P)), chunks=nK, ops=None, part=Pp, AB=AB,
                  osplit=nO, isplit=nI, fp32=False)
rec.update(N=M.N, group=len(M.little), stored=int(M.n), dim=int(M.dim), setup=M.setup,
           construct_s=round(time.time() - t1, 1), overlap=M.overlap, home_n=[int(h) for h in M.home_n],
           memory_bytes=M.memory, after_setup=pool_gb())
print(json.dumps(rec), flush=True)

xs, ys = M.empty(), M.empty()
for g, cd in M._loc():
    with cp.cuda.Device(cd['dev']):
        xs[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(g).standard_normal(M.home_n[g]), dtype=M.vdtype)
s = time.time(); M.matvec(xs, ys); rec['first_product_s'] = round(time.time() - s, 2)
prods = []
for _ in range(3):
    t = {}; s = time.time(); M.matvec(xs, ys, timing=t); s = time.time() - s
    prods.append(dict(seconds=round(s, 3), phases={f'{k[0]}{k[1]}': round(v, 4) for k, v in t.items()}))
rec['products'] = prods
rec['after_products'] = pool_gb()
print(json.dumps(dict(first_product_s=rec['first_product_s'], products=prods, after_products=rec['after_products'])), flush=True)
del xs, ys
for d in range(P):
    with cp.cuda.Device(d):
        cp.get_default_memory_pool().free_all_blocks()


def dump(al, be, ritz, steps_t, status):
    r = dict(rec, alpha=[float(a) for a in al], beta=[float(b) for b in be], ritz=ritz, step_seconds=steps_t,
             status=status, peak_pool=pool_gb())
    if ritz:
        r['energy'] = ritz[-1]; r['energy_per_site'] = ritz[-1] / M.N
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(r, f)
    os.replace(tmp, out)


# --- Lanczos: identical arithmetic to SU2DistSym.lanczos2, with logging ---
seed = 7
v, u = M.empty(), M.empty()
for g, cd in M._loc():
    with cp.cuda.Device(cd['dev']):
        u[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(seed + g).standard_normal(M.home_n[g]), dtype=M.vdtype)
M.matvec(u, v)
for g, cd in M._loc():
    with cp.cuda.Device(cd['dev']):
        u[g].fill(0)
nrm = np.sqrt(M.dot(v, v)); M._scale(1.0 / nrm, v)
al, be, ritz, steps_t = [], [], [], []
b = 0.0; last = None; tL = time.time(); status = 'maxit'
for it in range(maxit):
    ts = time.time()
    if b:
        M._rescale(-b, u, v)
    M.matvec(v, u, accumulate=True)
    a = M.dot(v, u); M._axpby(-a, v, 1.0, u)
    al.append(a); b = np.sqrt(M.dot(u, u)); be.append(b)
    e = None
    if it >= 3:
        e = float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]); ritz.append(e)
    steps_t.append(round(time.time() - ts, 3))
    print(f'step {it + 1} a={a:.15f} b={b:.15f} e={e} t={steps_t[-1]}', flush=True)
    if (it + 1) % 10 == 0:
        dump(al, be, ritz, steps_t, 'running')
    if e is not None and last is not None and abs(e - last) < tol:
        status = 'converged'; break
    if e is not None:
        last = e
    M._rescale(1.0 / b, u, v)
    v, u = u, v
rec['lanczos_seconds'] = round(time.time() - tL, 1)
dump(al, be, ritz, steps_t, status)
print(json.dumps(dict(status=status, steps=len(al), energy=ritz[-1] if ritz else None,
                      energy_per_site=(ritz[-1] / M.N) if ritz else None, lanczos_seconds=rec['lanczos_seconds'],
                      peak_pool=pool_gb())), flush=True)
