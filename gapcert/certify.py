"""From a solved phase-1 problem to a certificate file (floating point; the certificate is then checked in
exact arithmetic by verify.py, which does not import this module).

The certificate is a list of integer matrices W (one per block; the positive semidefinite multiplier is
W W^T / 4^bits, averaged over the lattice group by the verifier), a list of equality generators with
multipliers, and the value Delta.  Nothing in it comes from an exact diagonalisation.
"""
import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from . import sdp
from .relax import FAM_ID


def group_average_rows(ops, W):
    """rows (orbit representatives) of the group average of W W^T"""
    ng = ops.idx.shape[0]
    Y = np.zeros((len(ops.reps), ops.nops))
    for g in range(ng):
        Wg = ops.sgn[g][:, None] * W[ops.idx[g]]
        Y += Wg[ops.reps] @ Wg.T
    return Y / ng


def raw_functional(prob, Ws, Delta):
    """coefficient vector R with  sum_blocks tr(Y_sym block-matrix(m)) = R . m  for all m"""
    R = np.zeros(prob.ms.nvar)
    sign = -1.0 if prob.kind == 'upper' else 1.0
    for (fam, what, W) in Ws:
        ops = prob.opsets[fam]
        _, FM, FK = prob.fam[fam]
        Y = group_average_rows(ops, W) * ops.orbit_size[:, None]
        y = Y.ravel()
        if what == 'M':
            R += FM.T @ y
        elif what == 'K':
            R += FK.T @ y
        else:
            R += FK.T @ y + sign * Delta * (FM.T @ y)
    return R


def select_rows(E, log, seed=0, tol=1e-9):
    """a maximal independent subset of the rows of E (sparse, many more rows than columns)"""
    E = E.tocsr()
    n = E.shape[1]
    rng = np.random.default_rng(seed)
    nrm = np.sqrt(np.asarray(E.multiply(E).sum(axis=1)).ravel())
    good = np.nonzero(nrm > 1e-9)[0]                # rows that are rounding noise are not equalities
    nrm = np.where(nrm > 1e-9, nrm, 1.0)
    chosen = np.zeros(0, np.int64)
    pool = good[rng.permutation(len(good))]
    Gm = (E[good].T @ sp.diags(1.0 / nrm[good] ** 2) @ E[good]).toarray()
    w = np.linalg.eigvalsh(Gm)
    target = int((w > tol * w[-1]).sum())
    pos = 0
    while True:
        take = pool[pos:pos + 6 * n]
        pos += len(take)
        cand = np.concatenate([chosen, take])
        A = (sp.diags(1.0 / nrm[cand]) @ E[cand]).toarray()
        Q, Rr, piv = sla.qr(A.T, mode='economic', pivoting=True)
        d = np.abs(np.diag(Rr))
        r = int((d > tol * d[0]).sum())
        chosen = cand[piv[:r]]
        if r >= target or pos >= len(pool):
            break
    log("  equality rows: %d independent selected out of %d (rank %d)" % (len(chosen), E.shape[0], target))
    return np.sort(chosen)


def _finish(prob, r, Delta, bits, log, t0, claim, sigma, objective):
    Ws = []
    for b, X in zip(r['blocks'], r['duals']):
        w, V = np.linalg.eigh(0.5 * (X + X.T))
        keep = w > 1e-14 * max(w[-1], 1e-300)
        if not keep.any():
            continue
        L = V[:, keep] * np.sqrt(w[keep])
        C1 = prob.bases[b.meta['fam']][b.meta['irrep']][0]
        Wf = C1 @ (b.Q @ L)
        Wi = np.rint(Wf * 2.0 ** bits)
        assert np.abs(Wi).max() < 2.0 ** 46
        Ws.append((b.meta['fam'], b.meta['what'], Wi / 2.0 ** bits, Wi.astype(np.int64)))
    R = raw_functional(prob, [(f, w, W) for f, w, W, _ in Ws], float(Delta))
    if objective is not None:
        R = R + sigma * objective
    # multipliers of the equalities
    if not hasattr(prob, 'eq_sel'):
        prob.eq_sel = select_rows(prob.Eraw, log)
    Es = prob.Eraw[prob.eq_sel].toarray()
    A = np.concatenate([Es.T, np.eye(prob.ms.nvar)[:, :1]], axis=1)
    sol, *_ = np.linalg.lstsq(A, R, rcond=None)
    lam = np.round(sol[:-1] * 2.0 ** 60) / 2.0 ** 60
    resid = R - Es.T @ lam
    c = resid[0]
    resid[0] = 0.0
    beta = 3.0 ** prob.ms.rep_ndim
    slack = float(np.abs(resid) @ beta)
    if claim == 'gap':
        log("  float check: constant %+.6e, residual bound %.3e  ->  %s   (%.1f s)"
            % (c, slack, "contradiction, bound holds" if c + slack < 0 else "NOT conclusive", time.time() - t0))
    else:
        log("  float check: %s of the target level %s %.9f  (constant %.9f, residual bound %.3e; %.1f s)"
            % ("energy", "<=" if sigma > 0 else ">=", sigma * (c + slack), c, slack, time.time() - t0))
    cert = dict(kind=prob.kind, claim=claim, sigma=int(sigma), N=prob.N, bonds=np.array(prob.bonds), Delta=str(Delta),
                bits=bits, jmax=prob.ms.jmax, lam=-lam, eq_desc=prob.eq_desc[prob.eq_sel],
                nullA=prob.null_sets[0], nullB=prob.null_sets[1],
                float_constant=c, float_slack=slack)
    for fam, ops in prob.opsets.items():
        cert['ops_%s_P' % fam] = ops.P.astype(np.int16)
        cert['ops_%s_C' % fam] = ops.C.astype(np.int64)
        assert np.array_equal(ops.C, np.rint(ops.C))
    cert['blocks'] = json.dumps([(f, w) for f, w, _, _ in Ws])
    for k, (f, w, _, Wi) in enumerate(Ws):
        cert['W_%d' % k] = Wi
    return cert, c, slack, r


def extract(prob, Delta, rho=1e3, margin=1e-4, bits=40, log=print, solver=None, result=None):
    """gap claim: solve at Delta, build the certificate dict and report the floating-point check"""
    t0 = time.time()
    r = result or sdp.phase1_ipm(prob, float(Delta), early=True, rho=rho, margin=margin)
    log("  solve at Delta=%s: status %s, value %+.3e, pobj %+.3e, %d it, %.1f s"
        % (Delta, r['info']['phasevalue'], r['t'], r['pobj'], r['iters'], r['time']))
    return _finish(prob, r, Delta, bits, log, t0, 'gap', 0, None)


def extract_energy(prob, sigma, rho=1e2, bits=40, log=print, gap=1e-6):
    """energy claim: sigma=+1 proves  E <= bound,  sigma=-1 proves  E >= bound, for the level the problem
    describes (lowest S=0 level for the upper problem, lowest S=1 level for the lower problem)."""
    t0 = time.time()
    cvec = sdp.energy_vector(prob)
    r = sdp.linear_range(prob, cvec, sigma, rho=rho, gap=gap)
    log("  energy %s: status %s, bound %.9f, estimate %.9f, %d it, %.1f s"
        % ("max" if sigma > 0 else "min", r['status'], r['bound'], r['est'], r['it'], r['time']))
    return _finish(prob, r, 0, bits, log, t0, 'energy', sigma, cvec)


def save(cert, path):
    np.savez_compressed(path, **cert)
