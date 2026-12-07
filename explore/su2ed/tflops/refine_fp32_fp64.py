#!/usr/bin/env python3
"""Ground state with FP32 products and a few FP64 products: FP32 Lanczos, then correction steps.

1. FP32 two-vector Lanczos (SU2DistSym with fp32=True, the same arithmetic as lanczos2) until the lowest Ritz value
   changes by less than tol32; a second pass regenerates the Lanczos vectors from the stored coefficients and adds up
   the Ritz vector x in FP64.
2. Correction steps.  One FP64 product gives w = H x, theta = x.w, r = w - theta x.  If |r| <= res_tol: stop.
   Otherwise solve the projected correction equation (I - x x^T)(H - theta)(I - x x^T) t = -r, t orthogonal to x,
   by conjugate gradients whose products are FP32 (vectors and scalars FP64), to a relative residual eta; x <- x + t,
   normalised.  The operator is positive definite on the complement of x while theta lies below the second
   eigenvalue of the sector.  Option "cg32": the CG vectors are FP32 (right-hand side scaled to unit norm, dot
   products accumulated in FP64), which removes four FP64 vectors.
   The steps also end when the residual falls by less than 10x over one step while the energy bound below is already
   under 1e-13 |theta| (the rounding floor of the FP32 correction); "converged" in the record says whether either
   stop was reached.

Every product is counted.  The energy error bound 0 <= theta - E0 <= |r|^2 / (lambda_1 - theta) uses lambda_1 from
the second Ritz value of the FP32 run (an estimate, not a bound).  Optional: an FP64 two-vector Lanczos in the same
job for comparison ("ref").

    python refine_fp32_fp64.py OUT.json A1x A1y A2x A2y S K irrep cards chunks [tol32=1e-8] [eta=1e-4]
                               [res_tol=1e-9] [ref] [cg32]"""
import sys, os, time, json
import numpy as np
import cupy as cp

sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'explore', 'su2ed'))
import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_distsym as DS

a = sys.argv[1:]
out = a[0]
A1, A2 = (int(a[1]), int(a[2])), (int(a[3]), int(a[4]))
St, Kname, irr = int(a[5]), a[6], a[7]
P = int(a[8]); nK, nO, nI = ([int(x) for x in a[9].split('x')] + [1, 1])[:3]
opt = [x for x in a[10:] if x not in ('ref', 'cg32')]
tol32 = float(opt[0]) if len(opt) > 0 else 1e-8
eta = float(opt[1]) if len(opt) > 1 else 1e-4
res_tol = float(opt[2]) if len(opt) > 2 else 1e-9
do_ref = 'ref' in a[10:]
do_cg32 = 'cg32' in a[10:]
MAXIT32, MAX_OUTER, MAX_CG = 1500, 8, 1000
E_TOL = 1e-13                           # relative energy bound below which a slowly falling residual ends the steps

rec = dict(cluster=[list(A1), list(A2)], S=St, K=Kname, irrep=irr, cards=P, chunks=[nK, nO, nI], tol32=tol32, eta=eta,
           res_tol=res_tol, cg32=do_cg32, env={k: v for k, v in os.environ.items() if k.startswith('SU2ED_')})
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
K = Pp.zero if Kname == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
kw = dict(devices=list(range(P)), chunks=nK, osplit=nO, isplit=nI, part=Pp, AB=AB, log=lambda *x: None)
M32 = DS.SU2DistSym(A1, A2, K, St, irr, fp32=True, **kw)
M64 = DS.SU2DistSym(A1, A2, K, St, irr, fp32=False, **kw)
assert [list(np.asarray(o)) for o in M32.home_orbs] == [list(np.asarray(o)) for o in M64.home_orbs]
loc = M64._loc(); hn = M64.home_n
rec.update(N=M64.N, stored=int(M64.n), dim=int(M64.dim), setup_s=round(time.time() - t0, 1))
print(json.dumps(rec), flush=True)

count = dict(fp32=0, fp64=0); tprod = dict(fp32=0.0, fp64=0.0)


def zeros64():
    out_ = []
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            out_.append(cp.zeros(max(hn[g], 1), dtype=cp.float64))
    return out_


def dot(u, v):
    s = 0.0
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            s += float(cp.dot(u[g][:hn[g]], v[g][:hn[g]]))
    return s


def axpy(al, x, y):                     # y += al x
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            y[g][:hn[g]] += al * x[g][:hn[g]]


def scal(al, x):
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            x[g][:hn[g]] *= al


def copy(x, y):
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            y[g][:hn[g]] = x[g][:hn[g]]


def mv32(M, xs, ys, accumulate=False):
    M._sync(); t = time.time(); M.matvec(xs, ys, accumulate=accumulate); M._sync()
    tprod['fp32'] += time.time() - t; count['fp32'] += 1


# ---- 1. FP32 Lanczos, pass 1 (coefficients), the arithmetic of lanczos2
seed = 7
v, u = M32.empty(), M32.empty()


def start(v, u):
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            u[g][:hn[g]] = cp.asarray(np.random.default_rng(seed + g).standard_normal(hn[g]), dtype=M32.vdtype)
    mv32(M32, u, v)
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            u[g].fill(0)
    nrm = np.sqrt(M32.dot(v, v)); M32._scale(1.0 / nrm, v)


tL = time.time()
start(v, u)
al, be, ritz = [], [], []
b = 0.0; last = None
for it in range(MAXIT32):
    if b:
        M32._rescale(-b, u, v)
    mv32(M32, v, u, accumulate=True)
    a_ = M32.dot(v, u); M32._axpby(-a_, v, 1.0, u)
    al.append(a_); b = np.sqrt(M32.dot(u, u)); be.append(b)
    if it >= 3:
        e = float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]); ritz.append(e)
        if last is not None and abs(e - last) < tol32:
            break
        last = e
    M32._rescale(1.0 / b, u, v)
    v, u = u, v
m = len(al)
T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
ev, evec = np.linalg.eigh(T)
y = evec[:, 0]
lam1_est = float(ev[1]) if ev[1] - ev[0] > 1e-6 * abs(ev[0]) else float(ev[2])    # skip a ghost copy of the lowest
rec['fp32_lanczos'] = dict(steps=m, ritz0=float(ev[0]), ritz_next=[float(x) for x in ev[1:4]], lambda1_estimate=lam1_est,
                           products=count['fp32'], seconds=round(time.time() - tL, 1))
print(json.dumps(rec['fp32_lanczos']), flush=True)

# ---- pass 2: the same vectors again from the stored coefficients, Ritz vector added up in FP64
tL = time.time()
x = zeros64()
v, u = M32.empty(), M32.empty()
start(v, u)
b = 0.0
for j in range(m):
    for g, cd in loc:                   # x += y_j q_j  (q_j = v)
        with cp.cuda.Device(cd['dev']):
            x[g][:hn[g]] += y[j] * v[g][:hn[g]].astype(cp.float64)
    if j == m - 1:
        break
    if b:
        M32._rescale(-b, u, v)
    mv32(M32, v, u, accumulate=True)
    M32._axpby(-al[j], v, 1.0, u)
    b = be[j]
    M32._rescale(1.0 / b, u, v)
    v, u = u, v
scal(1.0 / np.sqrt(dot(x, x)), x)
del v, u
rec['fp32_ritz_vector'] = dict(products=count['fp32'] - rec['fp32_lanczos']['products'], seconds=round(time.time() - tL, 1))

# ---- 2. correction steps
w, r = zeros64(), zeros64()
if do_cg32:
    t_, rr, p, q, x32 = (M32.empty() for _ in range(5))
    xs32 = ys32 = None
else:
    x32 = None
    xs32, ys32 = M32.empty(), M32.empty()
    t_, rr, p, q = (zeros64() for _ in range(4))


def mv64(xv, yv):
    M64._sync(); t = time.time(); M64.matvec(xv, yv); M64._sync()
    tprod['fp64'] += time.time() - t; count['fp64'] += 1


def op32(pv, qv, theta, xv):            # qv = (I - x x^T)(H32 - theta) pv, pv orthogonal to x
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            xs32[g][:hn[g]] = pv[g][:hn[g]].astype(cp.float32)
    mv32(M32, xs32, ys32)
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            qv[g][:hn[g]] = ys32[g][:hn[g]].astype(cp.float64) - theta * pv[g][:hn[g]]
    axpy(-dot(xv, qv), xv, qv)


def op32_cg32(pv, qv, theta, xv32):     # FP32 CG operator: qv = (I - x32 x32^T)(H32 - theta) pv
    mv32(M32, pv, qv)
    t32 = np.float32(theta)
    for g, cd in loc:
        with cp.cuda.Device(cd['dev']):
            qv[g][:hn[g]] -= t32 * pv[g][:hn[g]]
    M32._axpby(-M32.dot(xv32, qv), xv32, 1.0, qv)


outer = []
prev_rn = None
for k in range(MAX_OUTER + 1):
    mv64(x, w)
    theta = dot(x, w)
    copy(w, r); axpy(-theta, x, r)
    rn = float(np.sqrt(dot(r, r)))
    o = dict(k=k, theta=theta, residual=rn, bound=rn * rn / max(lam1_est - theta, 1e-300),
             fp32_products=count['fp32'], fp64_products=count['fp64'])
    outer.append(o)
    print(json.dumps(o), flush=True)
    if rn <= res_tol or k == MAX_OUTER:
        break
    if prev_rn is not None and rn > 0.1 * prev_rn and o['bound'] <= E_TOL * max(1.0, abs(theta)):
        o['stop'] = 'slow_reduction'     # at the rounding floor of the FP32 correction, energy already converged
        break
    prev_rn = rn
    if do_cg32:
        r_scale = rn
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']):
                x32[g][:hn[g]] = x[g][:hn[g]].astype(cp.float32)
                t_[g].fill(0)
                rr[g][:hn[g]] = (-r[g][:hn[g]] / r_scale).astype(cp.float32)
        M32._axpby(-M32.dot(x32, rr), x32, 1.0, rr)
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']):
                p[g][:hn[g]] = rr[g][:hn[g]]
        rho = M32.dot(rr, rr); r0 = np.sqrt(rho); ncg = 0
        while ncg < MAX_CG:
            op32_cg32(p, q, theta, x32); ncg += 1
            pq = M32.dot(p, q)
            if pq <= 0:
                o['cg_stop'] = 'indefinite'; break
            alpha = rho / pq
            M32._axpby(alpha, p, 1.0, t_); M32._axpby(-alpha, q, 1.0, rr)
            rho_n = M32.dot(rr, rr)
            if np.sqrt(rho_n) <= eta * r0:
                break
            M32._scale(rho_n / rho, p); M32._axpby(1.0, rr, 1.0, p); rho = rho_n
        o.update(cg_steps=ncg, cg_relres=float(np.sqrt(M32.dot(rr, rr)) / max(r0, 1e-300)))
        s_tx = 0.0
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']):
                s_tx += float(cp.dot(x[g][:hn[g]], r_scale * t_[g][:hn[g]].astype(cp.float64)))
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']):
                x[g][:hn[g]] += r_scale * t_[g][:hn[g]].astype(cp.float64) - s_tx * x[g][:hn[g]]
        scal(1.0 / np.sqrt(dot(x, x)), x)
    else:
        for g, cd in loc:                   # CG on the projected correction equation, start t = 0
            with cp.cuda.Device(cd['dev']):
                t_[g].fill(0)
                rr[g][:hn[g]] = -r[g][:hn[g]]
        axpy(-dot(x, rr), x, rr)
        copy(rr, p)
        rho = dot(rr, rr); r0 = np.sqrt(rho); ncg = 0
        while ncg < MAX_CG:
            op32(p, q, theta, x); ncg += 1
            pq = dot(p, q)
            if pq <= 0:
                o['cg_stop'] = 'indefinite'; break
            alpha = rho / pq
            axpy(alpha, p, t_); axpy(-alpha, q, rr)
            rho_n = dot(rr, rr)
            if np.sqrt(rho_n) <= eta * r0:
                break
            scal(rho_n / rho, p); axpy(1.0, rr, p); rho = rho_n
        o.update(cg_steps=ncg, cg_relres=float(np.sqrt(dot(rr, rr)) / r0))
        axpy(-dot(x, t_), x, t_)
        axpy(1.0, t_, x)
        scal(1.0 / np.sqrt(dot(x, x)), x)

pool_b = 0
for _, cd in loc:
    with cp.cuda.Device(cd['dev']):
        pool_b += cp.get_default_memory_pool().total_bytes()
rec['pool_gib'] = round(pool_b / 2**30, 3)

rec['outer'] = outer
fin = outer[-1]
tot = count['fp32'] + count['fp64']
rec.update(energy=fin['theta'], residual=fin['residual'], energy_error_estimate=fin['bound'],
           converged=bool(fin['residual'] <= res_tol or fin['bound'] <= E_TOL * max(1.0, abs(fin['theta']))),
           products=dict(count), product_seconds={k_: round(v_, 2) for k_, v_ in tprod.items()},
           mean_product_s={k_: round(tprod[k_] / max(count[k_], 1), 4) for k_ in count},
           fp64_share=count['fp64'] / tot)
print(json.dumps({k_: rec[k_] for k_ in ('energy', 'residual', 'energy_error_estimate', 'converged', 'products', 'mean_product_s',
                                          'fp64_share')}), flush=True)

if do_ref:                              # FP64 two-vector Lanczos, the reference of the same job
    del xs32, ys32, w, r, t_, rr, p, q, x32
    t = time.time()
    e, it, tl, tmv = M64.lanczos2()
    rec['fp64_lanczos'] = dict(energy=float(e), steps=it, products=it + 1, seconds=round(time.time() - t, 1),
                               product_seconds=round(tmv, 1))
    rec['diff_vs_fp64_lanczos'] = rec['energy'] - float(e)
    print(json.dumps(rec['fp64_lanczos']), flush=True)
with open(out, 'w') as f:
    json.dump(rec, f, indent=1)
