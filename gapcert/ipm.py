"""A dense primal-dual interior-point method for block linear matrix inequalities

    maximise  b.y   subject to   S_k = C_k - sum_i y_i A_k[i]  >= 0   (k = 1..blocks)
    minimise  sum_k tr(C_k X_k)   subject to   sum_k tr(A_k[i] X_k) = b_i,   X_k >= 0

(HKM direction, Mehrotra predictor-corrector, infeasible start).  The Schur complement is n x n with
n = number of free variables; block sizes of a few hundred are fine.  numpy or cupy.
"""
import time
import numpy as np


def _sym(M):
    return 0.5 * (M + M.transpose(-1, -2) if M.ndim == 3 else M + M.T)


def solve_lmi(C, A, b, tol=1e-8, maxit=150, xp=np, verbose=False, stop=None, init=None, step=0.95):
    """C: list of (m, m); A: list of (n, m, m); b: (n,).  `stop(pobj, dobj, pinf, dinf)` may end early.
    Returns dict(y, X, S, pobj, dobj, pinf, dinf, it, status)."""
    nb = len(C)
    n = len(b)
    C = [xp.asarray(c) for c in C]
    A = [xp.asarray(a) for a in A]
    b = xp.asarray(b)
    ms = [c.shape[0] for c in C]
    mtot = sum(ms)
    Av = [a.reshape(n, -1) for a in A]
    nC = float(max(1.0, max(float(xp.linalg.norm(c)) for c in C)))
    nb_ = float(1.0 + xp.linalg.norm(b))
    eye = [xp.eye(m) for m in ms]
    if init is None:
        na = max(float(xp.sqrt((a * a).sum(axis=1)).max()) for a in Av)
        xi = 10.0 * max(1.0, float(xp.abs(b).max()) / max(na, 1e-12)) * np.sqrt(max(ms))
        eta = 10.0 * max(1.0, nC, na) / 1.0
        X = [xi * e for e in eye]
        S = [eta * e for e in eye]
        y = xp.zeros(n)
    else:
        y, X, S = init
    t0 = time.time()
    status = 'maxit'
    hist = []
    for it in range(maxit):
        # residuals
        Rd = [C[k] - xp.tensordot(y, A[k], axes=1) - S[k] for k in range(nb)]
        AX = sum(Av[k] @ X[k].reshape(-1) for k in range(nb))
        rp = b - AX
        mu = sum(float((X[k] * S[k]).sum()) for k in range(nb)) / mtot
        pobj = sum(float((C[k] * X[k]).sum()) for k in range(nb))
        dobj = float(b @ y)
        pinf = float(xp.linalg.norm(rp)) / nb_
        dinf = max(float(xp.linalg.norm(r)) for r in Rd) / nC
        gap = abs(pobj - dobj) / (1.0 + abs(pobj) + abs(dobj))
        hist.append((it, pobj, dobj, pinf, dinf, mu))
        if verbose:
            print("  ipm %3d  pobj %+.6e  dobj %+.6e  pinf %.1e  dinf %.1e  mu %.1e  %.1fs"
                  % (it, pobj, dobj, pinf, dinf, mu, time.time() - t0), flush=True)
        if pinf < tol and dinf < tol and gap < tol:
            status = 'optimal'
            break
        if stop is not None:
            s = stop(pobj, dobj, pinf, dinf)
            if s:
                status = s
                break
        # factor S, build the Schur complement
        Sinv = []
        M = xp.zeros((n, n))
        ASinv = xp.zeros(n)
        XRdS = xp.zeros(n)
        ok = True
        for k in range(nb):
            try:
                L = xp.linalg.cholesky(S[k])
                if not bool(xp.isfinite(L).all()):
                    raise ValueError
            except Exception:
                ok = False
                break
            Li = xp.linalg.solve(L, eye[k])
            Si = Li.T @ Li
            Sinv.append(Si)
            G = X[k] @ A[k] @ Si                           # (n, m, m)
            M += Av[k] @ G.reshape(n, -1).T
            ASinv += Av[k] @ Si.reshape(-1)
            XRdS += Av[k] @ (X[k] @ Rd[k] @ Si).reshape(-1)
        if not ok:
            status = 'cholesky'
            break
        M = 0.5 * (M + M.T)
        try:
            Lm = xp.linalg.cholesky(M + 1e-14 * float(xp.trace(M)) / n * xp.eye(n))
            if not bool(xp.isfinite(Lm).all()):
                raise ValueError
        except Exception:
            status = 'schur'
            break

        def msolve(r):
            z = xp.linalg.solve(Lm, r)
            return xp.linalg.solve(Lm.T, z)

        def direction(sigma, corr):
            rhs = b - sigma * mu * ASinv + XRdS
            if corr is not None:
                rhs = rhs + corr
            dy = msolve(rhs)
            dS = [Rd[k] - xp.tensordot(dy, A[k], axes=1) for k in range(nb)]
            dX = [sigma * mu * Sinv[k] - X[k] - X[k] @ dS[k] @ Sinv[k] for k in range(nb)]
            return dy, dS, dX

        def maxstep(Z, dZ):
            a = 1e9
            for k in range(nb):
                try:
                    L = xp.linalg.cholesky(Z[k])
                    if not bool(xp.isfinite(L).all()):
                        raise ValueError
                except Exception:
                    return 0.0
                Li = xp.linalg.solve(L, eye[k])
                w = xp.linalg.eigvalsh(_sym(Li @ _sym(dZ[k]) @ Li.T))
                lm = float(w[0])
                if lm < 0:
                    a = min(a, -1.0 / lm)
            return a
        dy, dS, dX = direction(0.0, None)
        dXs = [_sym(d) for d in dX]
        ap = min(1.0, step * maxstep(X, dXs))
        ad = min(1.0, step * maxstep(S, dS))
        mu_aff = sum(float(((X[k] + ap * dXs[k]) * (S[k] + ad * dS[k])).sum()) for k in range(nb)) / mtot
        sigma = min(1.0, max(1e-4, (mu_aff / mu) ** 3)) if mu > 0 else 0.1
        corr = xp.zeros(n)
        for k in range(nb):
            corr += Av[k] @ (dX[k] @ dS[k] @ Sinv[k]).reshape(-1)
        dy2, dS2, dX2 = direction(sigma, corr)
        dX2 = [_sym(dX2[k] - dX[k] @ dS[k] @ Sinv[k]) for k in range(nb)]
        ap = min(1.0, step * maxstep(X, dX2))
        ad = min(1.0, step * maxstep(S, dS2))
        X = [_sym(X[k] + ap * dX2[k]) for k in range(nb)]
        S = [_sym(S[k] + ad * dS2[k]) for k in range(nb)]
        y = y + ad * dy2
        if ap < 1e-8 and ad < 1e-8:
            status = 'stalled'
            break
    to = (lambda z: z) if xp is np else (lambda z: xp.asnumpy(z))
    return dict(y=to(y), X=[to(x) for x in X], S=[to(s) for s in S], pobj=pobj, dobj=dobj, pinf=pinf, dinf=dinf,
                it=it, status=status, time=time.time() - t0, hist=hist)
