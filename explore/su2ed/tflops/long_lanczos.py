"""FP64 two-vector Lanczos for a fixed number of steps (no stop test): the lowest Ritz value per step, to compare with
the residual-converged energies of refine_fp32_fp64.py.

    python long_lanczos.py OUT.json A1x A1y A2x A2y S K irrep cards chunks steps"""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.join(os.getcwd(), 'explore', 'su2ed'))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_distsym as DS
a = sys.argv[1:]
A1, A2 = (int(a[1]), int(a[2])), (int(a[3]), int(a[4])); St, Kn, irr = int(a[5]), a[6], a[7]
P = int(a[8]); nK, nO, nI = ([int(x) for x in a[9].split('x')] + [1, 1])[:3]; maxit = int(a[10])
E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
K = Pp.zero if Kn == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
M = DS.SU2DistSym(A1, A2, K, St, irr, devices=list(range(P)), chunks=nK, osplit=nO, isplit=nI, part=Pp,
                  AB=AD.AdaptedBasis(E0, log=lambda *x: None), log=lambda *x: None)
v, u = M.empty(), M.empty()
for g, cd in M._loc():
    with cp.cuda.Device(cd['dev']):
        u[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(7 + g).standard_normal(M.home_n[g]))
M.matvec(u, v)
for g, cd in M._loc():
    with cp.cuda.Device(cd['dev']):
        u[g].fill(0)
M._scale(1.0 / np.sqrt(M.dot(v, v)), v)
al, be, ritz = [], [], []; b = 0.0; t0 = time.time()
for it in range(maxit):
    if b:
        M._rescale(-b, u, v)
    M.matvec(v, u, accumulate=True)
    x = M.dot(v, u); M._axpby(-x, v, 1.0, u); al.append(x); b = np.sqrt(M.dot(u, u)); be.append(b)
    if it >= 3:
        ritz.append(float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]))
    M._rescale(1.0 / b, u, v); v, u = u, v
r = dict(cluster=[A1, A2], S=St, K=Kn, irrep=irr, steps=maxit, seconds=round(time.time() - t0, 1), ritz=ritz,
         final=ritz[-1], min=min(ritz))
json.dump(r, open(a[0], 'w'))
print(json.dumps({k: r[k] for k in ('cluster', 'S', 'K', 'steps', 'seconds', 'final', 'min')}),
      [ritz[i] for i in (99, 149, 199, 249, 299, len(ritz) - 1) if i < len(ritz)], flush=True)
