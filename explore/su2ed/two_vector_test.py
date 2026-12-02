#!/usr/bin/env python3
"""Two-vector Lanczos with the product computed by chunks, against the unchunked three-vector run (one process per run,
so the memory peaks are those of that configuration).

    python explore/su2ed/two_vector_test.py A1x A1y A2x A2y S cards chunks mode steps [converge] [out_dir]
        mode ref: chunks must be 1; three-vector Lanczos; saves the product of a fixed vector per card and the Lanczos
                  coefficients of a fixed start vector (steps), in out_dir
        mode two: two-vector Lanczos; compares the product and the coefficients with the ref files in out_dir
        converge: also run the two-vector Lanczos to convergence (tol 1e-12) and report the energy
Prints one JSON line."""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D

a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
P, K, mode, steps = int(a[5]), int(a[6]), a[7], int(a[8])
converge = 'converge' in a[9:]
out = next((x for x in a[9:] if x not in ('converge',)), '/tmp/two_vector_test')
os.makedirs(out, exist_ok=True)
tag = f'{A1[0]}{A1[1]}{A2[0]}{A2[1]}_S{St}_P{P}'


def mem():
    r = []
    for g in range(P):
        with cp.cuda.Device(g):
            free, total = cp.cuda.runtime.memGetInfo()
            r.append(dict(pool_GB=round(cp.get_default_memory_pool().total_bytes() / 1e9, 3), device_used_GB=round((total - free) / 1e9, 3)))
    return r


def start(M):
    v = M.empty()
    for g, cd in enumerate(M.cards):
        with cp.cuda.Device(cd['dev']):
            v[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(100 + g).standard_normal(M.home_n[g]))
    return v


def poles(al, be, n=12):
    Tm = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    w, U = np.linalg.eigh(Tm)
    return w[:n], (U[0, :n] ** 2)


t0 = time.time()
M = D.SU2Dist(A1, A2, Stot=St, devices=list(range(P)), chunks=K, log=lambda *x: None)
rec = dict(cluster=[A1, A2], S=St, cards=P, chunks=K, mode=mode, dim=int(M.dim), setup=M.setup, setup_s=time.time() - t0,
           buffers_GB=[dict(home_piece=round(M.home_n[g] * 8 / 1e9, 3), xl=round(cd['xl'].nbytes / 1e9, 3), buf=round(cd['buf'].nbytes / 1e9, 3),
                            T=round(cd['T'].nbytes / 1e9, 3)) for g, cd in enumerate(M.cards)],
           memory_after_setup=mem())
# product of a fixed vector
x = start(M); y = M.empty(); M.matvec(x, y)
best, tm = np.inf, None
for _ in range(3):
    t = {}; s = time.time(); M.matvec(x, y, timing=t); s = time.time() - s
    if s < best:
        best, tm = s, t
rec['product_seconds'] = best; rec['phases'] = {f'{k_[0]}{k_[1]}': round(v_, 4) for k_, v_ in tm.items()}
if mode == 'ref':
    for g in range(P):
        np.save(f'{out}/{tag}_y{g}.npy', cp.asnumpy(y[g][:M.home_n[g]]))
else:
    d = 0.0; r = 0.0
    for g in range(P):
        yr = np.load(f'{out}/{tag}_y{g}.npy'); yg = cp.asnumpy(y[g][:M.home_n[g]])
        d = max(d, float(np.abs(yg - yr).max())); r = max(r, float(np.abs(yr).max()))
    rec['product_max_rel_diff_vs_ref'] = d / r
del x, y
for g in range(P):
    with cp.cuda.Device(g):
        cp.get_default_memory_pool().free_all_blocks()
# fixed number of Lanczos steps from the same start vector: coefficients, poles, weights
if mode == 'ref':
    v = start(M); vp = M.empty(); w = M.empty(); al, be = [], []; b = 0.0
    nrm = np.sqrt(M.dot(v, v))
    for g in range(P):
        with cp.cuda.Device(g):
            v[g] /= nrm
    for it in range(steps):                      # three-vector recurrence (as SU2Dist.lanczos)
        M.matvec(v, w); a_ = M.dot(v, w)
        for g in range(P):
            with cp.cuda.Device(g):
                w[g] -= a_ * v[g]
                if b:
                    w[g] -= b * vp[g]
        al.append(a_); b = np.sqrt(M.dot(w, w)); be.append(b)
        vp, v = v, vp
        for g in range(P):
            with cp.cuda.Device(g):
                v[g][...] = w[g] / b
    np.save(f'{out}/{tag}_ab.npy', np.array([al, be]))
    rec['memory_peak'] = mem()
    del v, vp, w
else:
    e, n, tl, tmv, al, be = M.lanczos2(steps=steps, start=start(M))
    rec['memory_peak'] = mem()
    ref = np.load(f'{out}/{tag}_ab.npy')
    pr, wr = poles(ref[0], ref[1]); pt, wt = poles(np.array(al), np.array(be))
    rec['coef_max_diff'] = float(max(np.abs(np.array(al) - ref[0]).max(), np.abs(np.array(be) - ref[1]).max()))
    rec['poles_max_diff'] = float(np.abs(pt - pr).max()); rec['weights_max_diff'] = float(np.abs(wt - wr).max())
    rec['lowest_poles'] = [float(p_) for p_ in pt[:4]]; rec['lowest_weights'] = [float(w_) for w_ in wt[:4]]
if converge:
    e, n, tl, tmv, al, be = M.lanczos2(tol=1e-12, maxit=600)
    rec.update(energy=float(e), steps=n, lanczos_seconds=tl, product_seconds_in_lanczos=tmv, memory_peak_converge=mem())
print(json.dumps(rec), flush=True)
