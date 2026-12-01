"""Phase-1 semidefinite programs for the two relaxations and the bisection on Delta (floating point)."""
import time
import numpy as np
import scipy.sparse as sp


def common_kernel(mats, tol=1e-9):
    """orthonormal basis of the complement of the common kernel of a stack of symmetric matrices"""
    S = np.zeros(mats[0].shape[1:])
    for T in mats:
        A = T.transpose(1, 0, 2).reshape(T.shape[1], -1)
        S += A @ A.T
    w, V = np.linalg.eigh(S)
    keep = w > tol * max(w[-1], 1e-300)
    return V[:, keep], int((~keep).sum())


def prepare(prob, log=print):
    """facial reduction by common kernels; stores reduced coefficient arrays on the blocks"""
    for b in prob.blocks:
        mats = [b.T] + ([b.TN] if b.TN is not None else [])
        Q, nk = common_kernel(mats)
        b.Q = Q
        b.Tr = Q.T @ b.T @ Q
        b.TNr = Q.T @ b.TN @ Q if b.TN is not None else None
        b.mr = Q.shape[1]
        b.nker = nk
    log("  block sizes after removing forced kernels: " +
        ", ".join("%s:%d(-%d)" % (b.name, b.mr, b.nker) for b in prob.blocks if b.mr))
    # keep only the directions of the free variables that the blocks can see
    nf = prob.Z.shape[1]
    Gm = np.zeros((nf, nf))
    for b in prob.blocks:
        if b.mr == 0:
            continue
        for T in ([b.Tr] + ([b.TNr] if b.TNr is not None else [])):
            A = T[1:].reshape(nf, -1)
            Gm += A @ A.T
    w, V = np.linalg.eigh(Gm)
    keep = w > 1e-11 * w[-1]
    prob.Vred = V[:, keep]
    for b in prob.blocks:
        if b.mr == 0:
            continue
        b.Tr = np.concatenate([b.Tr[:1], np.tensordot(prob.Vred.T, b.Tr[1:], axes=1)])
        if b.TNr is not None:
            b.TNr = np.concatenate([b.TNr[:1], np.tensordot(prob.Vred.T, b.TNr[1:], axes=1)])
    log("  %d of %d free directions enter the blocks (spectrum gap %.1e / %.1e)"
        % (keep.sum(), nf, w[keep].min() / w[-1], (w[~keep].max() / w[-1]) if (~keep).any() else 0))


def phase1_sdpa(prob, Delta, eps=1e-8, shift_all=False, verbose=False, threads=8):
    """maximise t  subject to  target blocks(Delta) - t*1 >= 0, other blocks >= 0.
    Returns dict(t, u, duals)."""
    import sdpap
    blocks = [b for b in prob.blocks if b.mr > 0]
    nf = prob.Vred.shape[1]
    sizes = [b.mr for b in blocks]
    tot = sum(s * s for s in sizes)
    cols = np.zeros((tot, nf + 2))
    off = 0
    for b in blocks:
        T = b.Tr if b.kind != 'target' else b.Tr - Delta * b.TNr
        s = b.mr
        cols[off:off + s * s, :nf + 1] = T.reshape(nf + 1, s * s).T
        if b.kind == 'target' or shift_all:
            cols[off:off + s * s, nf + 1] = -np.eye(s).ravel()
        off += s * s
    A = sp.csc_matrix(cols[:, 1:])
    bvec = -cols[:, 0]
    c = np.zeros(nf + 1)
    c[-1] = -1.0
    K = sdpap.SymCone(f=nf + 1)
    J = sdpap.SymCone(s=tuple(sizes))
    opt = {'epsilonStar': eps, 'epsilonDash': eps, 'maxIteration': 200,
           'print': 'display' if verbose else 'no', 'numThreads': threads,
           'lambdaStar': 1e3, 'omegaStar': 2.0, 'lowerBound': -1e5, 'upperBound': 1e5,
           'betaStar': 0.1, 'betaBar': 0.3, 'gammaStar': 0.9}
    t0 = time.time()
    x, y, info, timeinfo, sdpainfo = sdpap.solve(A, sp.csc_matrix(bvec[:, None]), sp.csc_matrix(c[:, None]), K, J, opt)
    x = np.asarray(x.todense()).ravel() if sp.issparse(x) else np.asarray(x).ravel()
    y = np.asarray(y.todense()).ravel() if sp.issparse(y) else np.asarray(y).ravel()
    duals = []
    off = 0
    for b in blocks:
        s = b.mr
        duals.append(y[off:off + s * s].reshape(s, s))
        off += s * s
    return dict(t=x[-1], u=prob.Vred @ x[:-1], w=x[:-1], duals=duals, blocks=blocks, info=sdpainfo, sdpap=info,
                time=time.time() - t0, Delta=Delta)


def block_values(prob, u, Delta):
    out = []
    ue = np.concatenate([[1.0], u])
    for b in prob.blocks:
        X = np.tensordot(ue, b.T, axes=1)
        if b.TN is not None:
            X = X - Delta * np.tensordot(ue, b.TN, axes=1)
        out.append((b.name, np.linalg.eigvalsh(X)[0] if b.m else 0.0, b.m))
    return out


def check_true(prob, m_true, Delta, log=print):
    """does a given vector of dimer correlators satisfy every constraint?"""
    res = np.abs(prob.E @ m_true).max()
    u = prob.Z.T @ (m_true - prob.m0)
    dev = np.abs(prob.m0 + prob.Z @ u - m_true).max()
    vals = block_values(prob, u, Delta)
    worst = min(v for _, v, _ in vals)
    log("  true state: equality residual %.2e, outside affine set by %.2e, smallest block eigenvalue %.3e"
        % (res, dev, worst))
    return res, dev, vals


def bisect(prob, lo, hi, direction, tol=1e-4, tneg=-1e-7, log=print, solver=None, **kw):
    """direction 'upper': infeasible for Delta > U*; find the smallest Delta declared infeasible.
       direction 'lower': infeasible for Delta < L*; find the largest Delta declared infeasible.
       [lo, hi] must bracket."""
    solver = solver or phase1_ipm
    hist = []
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = solver(prob, mid, **kw)
        st = r['info'].get('phasevalue')
        # a point is called infeasible only when multipliers proving it were found; anything else
        # (feasible, or the solver did not decide) is treated as not excluded
        if st == 'infeasible':
            infeasible = True
        elif st == 'optimal':
            infeasible = r['t'] < tneg and r.get('pobj', r['t']) < tneg
        elif st in ('Solved', 'AlmostSolved'):
            infeasible = r['t'] < tneg
        else:
            infeasible = False
        hist.append((mid, r['t'], r['time'], st))
        log("    Delta=%.6f  t=%+.3e  pobj=%+.3e  (%s, %.1f s, %d it, status %s)"
            % (mid, r['t'], r.get('pobj', np.nan), 'infeasible' if infeasible else 'feasible', r['time'],
               r.get('iters', -1), st))
        if direction == 'upper':
            if infeasible:
                hi = mid
            else:
                lo = mid
        else:
            if infeasible:
                lo = mid
            else:
                hi = mid
    return lo, hi, hist


def _svec_index(m):
    iu = np.triu_indices(m)            # row-major upper triangle
    # Clarabel wants the upper triangle column by column
    order = np.lexsort((iu[0], iu[1]))
    r, c = iu[0][order], iu[1][order]
    scale = np.where(r == c, 1.0, np.sqrt(2.0))
    return r, c, scale


def phase1(prob, Delta, eps=1e-9, verbose=False, threads=8, max_iter=200, rho=None):
    """the same phase-1 problem as lmi_data, solved with Clarabel"""
    import clarabel
    blocks, C, A, bb = lmi_data(prob, Delta, rho)
    ny = len(bb)
    rows_, rhs, cones, idx = [], [], [], []
    for c, a in zip(C, A):
        s = c.shape[0]
        r, cc, sc = _svec_index(s)
        rows_.append((a[:, r, cc] * sc[None, :]).T)          # S = C - sum y A  ->  A_cl y + s = b_cl
        rhs.append(c[r, cc] * sc)
        cones.append(clarabel.PSDTriangleConeT(s))
        idx.append((r, cc, sc))
    Acl = sp.csc_matrix(np.vstack(rows_))
    bcl = np.concatenate(rhs)
    P = sp.csc_matrix((ny, ny))
    st = clarabel.DefaultSettings()
    st.verbose = verbose
    st.max_iter = max_iter
    st.tol_gap_abs = eps
    st.tol_gap_rel = eps
    st.tol_feas = eps
    st.max_threads = threads
    t0 = time.time()
    sol = clarabel.DefaultSolver(P, -bb, Acl, bcl, cones, st).solve()
    y = np.array(sol.x)
    z = np.array(sol.z)
    duals = []
    off = 0
    for (r, cc, sc), c in zip(idx, C):
        s = c.shape[0]
        zz = z[off:off + len(r)] / sc
        Y = np.zeros((s, s))
        Y[r, cc] = zz
        Y[cc, r] = zz
        duals.append(Y)
        off += len(r)
    nf = prob.Vred.shape[1]
    pobj = sum(float((c * x).sum()) for c, x in zip(C, duals))
    return dict(t=float(bb @ y), pobj=pobj, u=prob.Vred @ y[:nf], w=y[:nf], duals=duals[:len(blocks)], blocks=blocks,
                info={'phasevalue': str(sol.status)}, sdpap={'phasevalue': str(sol.status)}, time=time.time() - t0,
                Delta=Delta, iters=sol.iterations, y=y, rho=rho, alld=duals)


def lmi_data(prob, Delta, rho=None):
    """Phase-1 problem in the form of ipm.solve_lmi.

    rho=None:  variables (w, t); maximise t with  target(Delta) - t >= 0, others >= 0.
    rho>0:     variables (w, t, s); maximise t - rho*s with  target(Delta) - t >= 0, others + s >= 0, s >= 0.
               The multipliers X then satisfy the same linear conditions plus  sum_others tr X <= rho, so a
               negative optimum is a certificate for the original problem; this form has interior points on
               both sides even when the relaxation pins the state to a single point."""
    blocks = [b for b in prob.blocks if b.mr > 0]
    nf = prob.Vred.shape[1]
    ny = nf + 1 + (1 if rho else 0)
    C, A = [], []
    for b in blocks:
        T = b.Tr if b.kind != 'target' else b.Tr - Delta * b.TNr
        a = np.zeros((ny, b.mr, b.mr))
        a[:nf] = -T[1:]
        if b.kind == 'target':
            a[nf] = np.eye(b.mr)
        elif rho:
            a[nf + 1] = -np.eye(b.mr)
        C.append(T[0].copy())
        A.append(a)
    bb = np.zeros(ny)
    bb[nf] = 1.0
    if rho:
        bb[nf + 1] = -rho
        a = np.zeros((ny, 1, 1))
        a[nf + 1, 0, 0] = -1.0
        C.append(np.zeros((1, 1)))
        A.append(a)
    return blocks, C, A, bb


def phase1_ipm(prob, Delta, tol=1e-8, margin=1e-6, verbose=False, xp=np, early=True, maxit=150, rho=None):
    """maximise t with our own interior-point method.  With early=True it stops as soon as the sign of the
    optimum is decided: a dual-feasible point with value > -margin/10 (feasible) or a primal point with small
    residual and objective < -margin (infeasible, with the multipliers that prove it)."""
    from . import ipm
    blocks, C, A, bb = lmi_data(prob, Delta, rho)

    def stop(pobj, dobj, pinf, dinf):
        if not early:
            return None
        if dinf < 1e-9 and dobj > -0.1 * margin:
            return 'feasible'
        if pinf < 1e-9 and pobj < -margin:
            return 'infeasible'
        return None
    r = ipm.solve_lmi(C, A, bb, tol=tol, xp=xp, verbose=verbose, stop=stop, maxit=maxit)
    y = r['y']
    nf = prob.Vred.shape[1]
    return dict(t=r['dobj'], pobj=r['pobj'], u=prob.Vred @ y[:nf], w=y[:nf], duals=r['X'][:len(blocks)], blocks=blocks,
                info={'phasevalue': r['status']}, sdpap={'phasevalue': r['status']}, time=r['time'], Delta=Delta,
                iters=r['it'], pinf=r['pinf'], dinf=r['dinf'], S=r['S'], y=y, rho=rho)


def ritz_with_state(prob, m, tol=1e-9):
    """Diagnostic: the bound that the target blocks give for a GIVEN vector of dimer correlators
    (e.g. exact ones): smallest generalized eigenvalue of (K, N).  Upper problem: Delta <= value.
    Lower problem: Delta >= value."""
    u = prob.Z.T @ (m - prob.m0)
    ue = np.concatenate([[1.0], u])
    best = np.inf
    for b in prob.blocks:
        if b.kind != 'target':
            continue
        K = np.tensordot(ue, b.T, axes=1)
        Nn = np.tensordot(ue, b.TN, axes=1)
        if prob.kind == 'lower':
            Nn = -Nn
        w, V = np.linalg.eigh(Nn)
        keep = w > tol * max(w[-1], 1e-300)
        if not keep.any():
            continue
        X = V[:, keep] / np.sqrt(w[keep])
        ev = np.linalg.eigvalsh(X.T @ K @ X)
        best = min(best, ev[0])
    return best if prob.kind == 'upper' else -best


def linear_range(prob, cvec, sense, rho=1e3, tol=1e-9, maxit=150, verbose=False, with_target=None, gap=None, xp=np):
    """bound on  cvec . m  over all points that pass the constraints (target blocks left out unless a
    Delta is given in with_target).  sense=+1: upper bound on the maximum, -1: lower bound on the minimum.
    Uses the bounded-multiplier form, so the returned number is a valid bound for the exact state."""
    from . import ipm
    blocks = [b for b in prob.blocks if b.mr > 0 and (b.kind != 'target' or with_target is not None)]
    nf = prob.Vred.shape[1]
    ny = nf + 1
    C, A = [], []
    for b in blocks:
        T = b.Tr if b.kind != 'target' else b.Tr - with_target * b.TNr
        a = np.zeros((ny, b.mr, b.mr))
        a[:nf] = -T[1:]
        a[nf] = -np.eye(b.mr)
        C.append(T[0].copy())
        A.append(a)
    a = np.zeros((ny, 1, 1))
    a[nf, 0, 0] = -1.0
    C.append(np.zeros((1, 1)))
    A.append(a)
    c0 = float(cvec @ prob.m0)
    cz = prob.Z.T @ cvec
    cw = prob.Vred.T @ cz
    unseen = np.linalg.norm(cz - prob.Vred @ cw)
    assert unseen < 1e-8 * max(1.0, np.linalg.norm(cz)), "the functional involves directions no block constrains"
    bb = np.zeros(ny)
    bb[:nf] = sense * cw
    bb[nf] = -rho
    def stop(pobj, dobj, pinf, dinf):
        # multipliers with a small residual whose bound is within `gap` of the best estimate are enough
        if gap is not None and pinf < 1e-10 and dinf < 1e-10 and pobj - dobj < gap:
            return 'close'
        return None
    r = ipm.solve_lmi(C, A, bb, tol=tol, maxit=maxit, verbose=verbose, stop=stop, xp=xp)
    # primal objective is an upper bound on  sense * (c.m - c0)  for every feasible point
    return dict(bound=sense * (r['pobj']) + c0, est=sense * r['dobj'] + c0, status=r['status'], pinf=r['pinf'],
                dinf=r['dinf'], it=r['it'], time=r['time'], duals=r['X'][:len(blocks)], blocks=blocks, pobj=r['pobj'],
                t=r['dobj'], iters=r['it'], info={'phasevalue': r['status']})


def energy_vector(prob):
    """H = sum_bonds (sigma.sigma / 4): the energy as a linear functional of the correlators"""
    ms = prob.ms
    c = np.zeros(ms.nvar)
    for (i, j) in prob.bonds:
        v = ms.vars_of(np.array([[i]]), np.array([[j]]))[0]
        c[v] += 0.25
    return c
