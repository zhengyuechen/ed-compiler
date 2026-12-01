"""Assembly of the two relaxations (floating point; the exact re-derivation is in verify.py).

Upper problem ("from the lowest singlet up"):  unknown = dimer correlators of the lowest S=0 level.
Lower problem ("from the lowest triplet down"): unknown = dimer correlators of the lowest S=1 level,
purified by two ancilla spins a, b (a triplet pair) into a singlet of N+2 spins.
"""
import itertools
import time
import numpy as np
import scipy.sparse as sp
from .algebra import (MomentSpace, compose, inverse, transposition, cycle, unique_perms, canonical,
                      perfect_matchings)
from .lattice import Group, extend_group


# ------------------------------------------------------------------ operator sets

class OpSet:
    """Real operators, each a combination of at most T permutations, closed under the group up to sign."""

    def __init__(self, n, terms, labels=None):
        self.n = n
        self.nops = len(terms)
        T = max(len(t) for t in terms)
        self.T = T
        self.P = np.tile(np.arange(n, dtype=np.int64), (self.nops, T, 1))
        self.C = np.zeros((self.nops, T))
        for k, t in enumerate(terms):
            for a, (c, p) in enumerate(t):
                self.P[k, a] = p
                self.C[k, a] = c
        self.labels = labels

    @staticmethod
    def _key(P, C):
        items = sorted((p.tobytes(), float(c)) for p, c in zip(P, C) if c != 0.0)
        s = 1.0 if items[0][1] > 0 else -1.0
        return tuple((b, c * s) for b, c in items), s

    def action(self, group):
        """idx[g, i], sgn[g, i] with  g . B_i = sgn * B_idx"""
        table = {}
        sign0 = np.empty(self.nops)
        for i in range(self.nops):
            k, s = self._key(self.P[i], self.C[i])
            assert k not in table, "duplicate operator"
            table[k] = i
            sign0[i] = s
        idx = np.empty((group.order, self.nops), np.int64)
        sgn = np.empty((group.order, self.nops))
        for a, (g, gi) in enumerate(zip(group.arr, group.inv_arr)):
            Pg = g[self.P[:, :, gi]]
            for i in range(self.nops):
                k, s = self._key(Pg[i], self.C[i])
                j = table[k]
                idx[a, i] = j
                sgn[a, i] = s * sign0[j]
        self.idx, self.sgn = idx, sgn
        rep = idx.min(axis=0)
        self.reps = np.unique(rep)
        self.rep_of = np.searchsorted(self.reps, rep)          # index into reps
        self.orbit_size = np.bincount(self.rep_of, minlength=len(self.reps))
        # for each op j a group element with g . rep = s * j
        self.g_of = np.empty(self.nops, np.int64)
        self.s_of = np.empty(self.nops)
        for ri, r in enumerate(self.reps):
            img = idx[:, r]
            first = {}
            for a in range(group.order):
                first.setdefault(int(img[a]), a)
            for j, a in first.items():
                self.g_of[j] = a
                self.s_of[j] = sgn[a, r]
        return idx, sgn

    def irrep_bases(self, group, irreps):
        """for every real irrep: list over partner rows r of matrices C_r (nops x mult)"""
        out = []
        n = self.nops
        cols = np.arange(n)
        for D in irreps:
            d = D.shape[1]
            Q = np.zeros((n, n))
            for a in range(group.order):
                np.add.at(Q, (self.idx[a], cols), d / group.order * D[a, 0, 0] * self.sgn[a])
            mult = int(round(np.trace(Q)))
            if mult == 0:
                out.append(None)
                continue
            w, V = np.linalg.eigh((Q + Q.T) / 2)
            assert abs(w[-mult] - 1) < 1e-8 and (mult == n or abs(w[-mult - 1]) < 1e-8)
            C1 = V[:, -mult:]
            Cs = [C1]
            for r in range(1, d):
                Qr = np.zeros((n, mult))
                for a in range(group.order):
                    np.add.at(Qr, self.idx[a], (d / group.order * D[a, r, 0] * self.sgn[a])[:, None] * C1)
                Cs.append(Qr)
            out.append(Cs)
        return out


def _strip(P, anc):
    """trace out a free maximally mixed ancilla point: remove it from its cycle, factor 1/2 if moved"""
    P = P.copy()
    moved = P[:, anc] != anc
    fac = np.where(moved, 0.5, 1.0)
    if moved.any():
        rows = np.nonzero(moved)[0]
        pre = np.argmax(P[rows] == anc, axis=1)
        P[rows, pre] = P[rows, anc]
        P[rows, anc] = anc
    return P, fac


class Forms:
    """collects (entry, permutation, coefficient) triples and turns them into linear forms over
    the dimer-correlator variables"""

    def __init__(self, ms, group, free_ancilla=None, npts=None):
        self.ms = ms
        self.group = group
        self.anc = free_ancilla
        self.nperm = 0
        self.dropped = 0
        self.stats = {}

    def forms(self, entry, P, coef, nentries, drop_large=False):
        if len(entry) == 0:
            return sp.csr_matrix((nentries, self.ms.nvar))
        P = np.asarray(P, dtype=np.int64)
        coef = np.asarray(coef, dtype=float)
        if self.anc is not None:
            P, fac = _strip(P, self.anc)
            coef = coef * fac
            P = P[:, :self.ms.n]
        if drop_large:
            # an entry is kept only if every one of its terms fits into the tracked correlators
            big = (P != np.arange(P.shape[1])[None, :]).sum(axis=1) > 2 * self.ms.jmax + 1
            if big.any():
                bad = np.zeros(nentries, bool)
                bad[entry[big]] = True
                keep = ~bad[entry]
                entry, P, coef = entry[keep], P[keep], coef[keep]
                self.dropped += int(bad.sum())
                if len(entry) == 0:
                    return sp.csr_matrix((nentries, self.ms.nvar))
        U, inv = unique_perms(P)
        Cn = canonical(U, self.group)
        U2, inv2 = unique_perms(Cn)
        self.nperm += len(U2)
        E = self.ms.expand(U2)
        S = sp.coo_matrix((coef, (entry, inv2[inv])), shape=(nentries, len(U2))).tocsr()
        F = (S @ E).tocsr()
        F.eliminate_zeros()
        return F


def rows(ops, reps, bonds, mode, right=None, left_ops=None):
    """Triples for  B_r^T B_j  (mode 'M'),  B_r^T [H, B_j]  (mode 'K'),  or  B_r^T B_j R  (mode 'R',
    R = list of (coef, perm)), for r in reps and all j.  Entry index = row_position * nops + j.
    H = sum_bonds (P_b / 2 - 1/4)."""
    L = left_ops if left_ops is not None else ops
    n = ops.n
    ent, perms, coefs = [], [], []
    jj = np.arange(ops.nops)
    for pos, r in enumerate(reps):
        for t1 in range(L.T):
            c1 = L.C[r, t1]
            if c1 == 0:
                continue
            a = inverse(L.P[r, t1])
            for t2 in range(ops.T):
                c2 = ops.C[:, t2]
                ok = c2 != 0
                if not ok.any():
                    continue
                R = ops.P[ok, t2]
                e = pos * ops.nops + jj[ok]
                cc = c1 * c2[ok]
                if mode == 'M':
                    ent.append(e); perms.append(a[R]); coefs.append(cc)
                elif mode == 'R':
                    aR = a[R]
                    for (cr, pr) in right:
                        ent.append(e); perms.append(aR[:, pr]); coefs.append(cc * cr)
                else:
                    aR = a[R]
                    for (u, v) in bonds:
                        touch = (R[:, u] != u) | (R[:, v] != v)
                        if not touch.any():
                            continue
                        tau = transposition(n, u, v)
                        ent.append(e[touch]); perms.append(a[tau][R[touch]]); coefs.append(0.5 * cc[touch])
                        ent.append(e[touch]); perms.append(aR[touch][:, tau]); coefs.append(-0.5 * cc[touch])
    if not ent:
        return np.zeros(0, np.int64), np.zeros((0, n), np.int64), np.zeros(0)
    return np.concatenate(ent), np.concatenate(perms), np.concatenate(coefs)


def transpose_rows(ops, F):
    """F holds rows (rep position, j) of a G-invariant matrix X[i, j]; returns the rows X[j, rep]
    in the same layout (so that F - transpose_rows(F) is the antisymmetric part)."""
    nops = ops.nops
    nreps = len(ops.reps)
    inv_idx_of = None
    rows_out = []
    src = np.empty(nreps * nops, np.int64)
    sg = np.empty(nreps * nops)
    ginv = ops._ginv
    for pos, r in enumerate(ops.reps):
        j = np.arange(nops)
        # X[j, r] = s_j * sgn[g_j^-1][r] * X[rep_j, idx[g_j^-1][r]]
        gi = ginv[ops.g_of[j]]
        src[pos * nops + j] = ops.rep_of[j] * nops + ops.idx[gi, r]
        sg[pos * nops + j] = ops.s_of[j] * ops.sgn[gi, r]
    S = sp.coo_matrix((sg, (np.arange(nreps * nops), src)), shape=(nreps * nops, nreps * nops)).tocsr()
    return S @ F


def block_family(ops, F, Zext, bases, symmetrize=True):
    """F: CSR (nreps*nops, nvar) rows of a G-invariant matrix.  Returns for every irrep the
    array T[beta, a, b] (beta = 0: constant part) of the block C_1^T X C_1 in reduced variables."""
    nops = ops.nops
    nreps = len(ops.reps)
    nb = Zext.shape[1]
    ZT = np.ascontiguousarray(Zext.T)
    # rows of the matrix in reduced variables: FZ[pos] = (nb, nops)
    FZ = [np.asarray(ZT @ F[pos * nops:(pos + 1) * nops].T) for pos in range(nreps)]
    out = []
    for Cs in bases:
        if Cs is None:
            out.append(None)
            continue
        d = len(Cs)
        m = Cs[0].shape[1]
        T = np.zeros((nb, m, m))
        Y = np.empty((nreps, nb, m))
        for C in Cs:
            for pos in range(nreps):
                Y[pos] = FZ[pos] @ C
            Wc = (ops.orbit_size / d)[:, None] * C[ops.reps]            # (nreps, m)
            T += np.tensordot(Wc.T, Y, axes=(1, 0)).transpose(1, 0, 2)  # (m, nb, m) -> (nb, m, m)
        if symmetrize:
            T = 0.5 * (T + T.transpose(0, 2, 1))
        out.append(T)
    return out


# ------------------------------------------------------------------ parallel evaluation of forms
_CTX = {}


def _task(args):
    name, mode, reps, right, drop, uniq = args
    ops = _CTX['ops'][name]
    fm = _CTX['fm']
    F = fm.forms(*rows(ops, reps, _CTX['bonds'], mode, right=right), len(reps) * ops.nops, drop_large=drop)
    if uniq is not None:
        # an equality task: uniq = (code, extra)
        F, keep = _unique_rows(F, return_index=True)
        return (F, _desc(uniq[0], name, ops, reps, uniq[1])[keep]), fm.nperm
    return F, fm.nperm


def par_forms(tasks, log=None):
    """tasks: list of (opset name, mode, reps, right, drop_large, unique_rows); returns list of CSR"""
    import os
    nproc = int(os.environ.get('GAPCERT_PROCS', '1'))
    if nproc <= 1 or len(tasks) <= 1:
        out = [_task(t)[0] for t in tasks]
        return out
    import multiprocessing as mp
    with mp.get_context('fork').Pool(min(nproc, len(tasks))) as pool:
        res = pool.map(_task, tasks, chunksize=1)
    _CTX['fm'].nperm += sum(r[1] for r in res)
    return [r[0] for r in res]


def _chunks(reps, nchunk):
    reps = list(reps)
    nchunk = max(1, min(nchunk, len(reps)))
    size = -(-len(reps) // nchunk)
    return [reps[i:i + size] for i in range(0, len(reps), size)]


def family_forms(name, ops, log):
    """M and K rows of one operator family (rows for the orbit representatives), in parallel chunks"""
    import os
    nproc = int(os.environ.get('GAPCERT_PROCS', '1'))
    ch = _chunks(ops.reps, 4 * nproc if nproc > 1 else 1)
    res = par_forms([(name, 'M', c, None, False, None) for c in ch] + [(name, 'K', c, None, False, None) for c in ch])
    FM = sp.vstack(res[:len(ch)]).tocsr()
    FK = sp.vstack(res[len(ch):]).tocsr()
    return FM, FK


# ------------------------------------------------------------------ operator lists

def scalar_ops(N, n, level, pairs=None):
    """lattice scalars: '1', all P_ij ('2'), three-cycles minus inverse ('3'), P_ij P_kl ('4')"""
    I = np.arange(n)
    terms = [[(1.0, I)]]
    pr = list(itertools.combinations(range(N), 2)) if pairs is None else pairs
    if '2' in level:
        for i, j in pr:
            terms.append([(1.0, transposition(n, i, j))])
    if '3' in level:
        for i, j, k in itertools.combinations(range(N), 3):
            c = cycle(n, (i, j, k))
            terms.append([(1.0, c), (-1.0, inverse(c))])
    if '4' in level:
        for q in itertools.combinations(range(N), 4):
            for pm in perfect_matchings(q):
                p = I.copy()
                for a, b in pm:
                    p[a], p[b] = b, a
                terms.append([(1.0, p)])
    return terms


def vector_parts(N, n, level):
    """lattice vector operators as (kind, sites, extra) with kind in:
       's'  sigma_i                      (level '1')
       'x'  sigma_i x sigma_j            (level '2')
       'sd' sigma_i P_jk                 (level '3')
       'xd' (sigma_i x sigma_j) P_kl     (level '4')"""
    out = []
    if '1' in level:
        out += [('s', (i,), ()) for i in range(N)]
    if '2' in level:
        out += [('x', (i, j), ()) for i, j in itertools.combinations(range(N), 2)]
    if '3' in level:
        for i in range(N):
            rest = [x for x in range(N) if x != i]
            out += [('sd', (i,), (j, k)) for j, k in itertools.combinations(rest, 2)]
    if '4' in level:
        for i, j in itertools.combinations(range(N), 2):
            rest = [x for x in range(N) if x not in (i, j)]
            out += [('xd', (i, j), (k, l)) for k, l in itertools.combinations(rest, 2)]
    return out


def _vec_terms(n, anc, kind, sites, extra):
    """the operator  V . sigma_anc  (up to a factor) as permutation terms"""
    I = np.arange(n)
    if kind in ('s', 'sd'):
        t = [(2.0, transposition(n, anc, sites[0])), (-1.0, I)]       # sigma_anc . sigma_i
    else:
        c = cycle(n, (anc, sites[0], sites[1]))
        t = [(1.0, c), (-1.0, inverse(c))]                            # ~ sigma_anc . (sigma_i x sigma_j)
    if extra:
        tau = transposition(n, extra[0], extra[1])
        t = [(c, p[tau]) for c, p in t]
    return t


# ------------------------------------------------------------------ problems

class Block:
    def __init__(self, name, T, kind='psd', TN=None, meta=None):
        self.name = name
        self.T = T            # (1 + nfree, m, m): constant part first
        self.TN = TN          # for target blocks: the matrix multiplying -Delta
        self.kind = kind
        self.meta = meta or {}
        self.m = T.shape[1]


class Problem:
    pass


def _reduce_equalities(E, log, rtol=1e-9):
    """E: sparse (neq, nvar), E m = 0 with m[0] = 1.  Returns m0 (particular), Z (orthonormal null basis)."""
    E = E.tocsr()
    nrm = np.sqrt(np.asarray(E.multiply(E).sum(axis=1)).ravel())
    keep = nrm > 1e-11
    E = sp.diags(1.0 / nrm[keep]) @ E[keep]
    nvar = E.shape[1]
    A = E[:, 1:]
    e0 = np.asarray(E[:, 0].todense()).ravel()
    Nm = (A.T @ A).toarray()
    w, V = np.linalg.eigh(Nm)
    thr = rtol * w[-1]
    pos = w > thr
    rank = int(pos.sum())
    rhs = -(A.T @ e0)
    mp = V[:, pos] @ ((V[:, pos].T @ rhs) / w[pos])
    res = np.abs(A @ mp + e0).max() if len(e0) else 0.0
    Z = np.zeros((nvar, nvar - 1 - rank))
    Z[1:] = V[:, ~pos]
    m0 = np.concatenate([[1.0], mp])
    log("  equalities: %d rows, rank %d of %d variables, %d free; residual %.1e; gap in spectrum %.1e / %.1e"
        % (E.shape[0], rank, nvar - 1, nvar - 1 - rank, res,
           w[pos].min() / w[-1] if rank else 0, (w[~pos].max() / w[-1]) if rank < nvar - 1 else 0))
    return m0, Z, E


def null_relations(ms, pts):
    """Linear relations among the dimer correlators of 8 points: for disjoint 4-sets A, B the
    determinant det[sigma_a . sigma_b] vanishes (four vectors in three dimensions)."""
    if ms.jmax < 4:
        return sp.csr_matrix((0, ms.nvar)), (np.zeros((0, 4), np.int64), np.zeros((0, 4), np.int64))
    perms = list(itertools.permutations(range(4)))

    def sign(p):
        s = 1
        for i in range(4):
            for j in range(i + 1, 4):
                if p[i] > p[j]:
                    s = -s
        return s
    sg = np.array([sign(p) for p in perms], float)
    pa = np.array(perms)
    rowsA, rowsB = [], []
    for S in itertools.combinations(pts, 8):
        for A in itertools.combinations(S[1:], 3):
            A = (S[0],) + A
            B = tuple(x for x in S if x not in A)
            rowsA.append(A)
            rowsB.append(B)
    A = np.array(rowsA, dtype=np.int64)
    B = np.array(rowsB, dtype=np.int64)
    R = len(A)
    a = np.repeat(A[:, None, :], 24, axis=1).reshape(-1, 4)
    b = B[:, pa].reshape(-1, 4)
    v = ms.vars_of(a, b).reshape(R, 24)
    M = sp.coo_matrix((np.tile(sg, R), (np.repeat(np.arange(R), 24), v.ravel())), shape=(R, ms.nvar)).tocsr()
    M.sum_duplicates()
    M.eliminate_zeros()
    return M, (A, B)


def _unique_rows(E, decimals=9, return_index=False):
    E = E.tocsr()
    E.eliminate_zeros()
    seen = {}
    keep = []
    for r in range(E.shape[0]):
        lo, hi = E.indptr[r], E.indptr[r + 1]
        if hi == lo:
            continue
        idx = E.indices[lo:hi]
        val = E.data[lo:hi]
        o = np.argsort(idx)
        val = val[o]
        piv = val[np.argmax(np.abs(val) > 1e-12)]
        key = (idx[o].tobytes(), np.round(val / piv, decimals).tobytes())
        if key not in seen:
            seen[key] = r
            keep.append(r)
    keep = np.array(keep, dtype=np.int64)
    return (E[keep], keep) if return_index else E[keep]


FAM_ID = {'S': 0, 'V': 1, 'P': 2, 'X': 3}
EQ_STAT, EQ_SING, EQ_PAB, EQ_NULL = 0, 1, 2, 3


def _desc(code, name, ops, reps, extra=0):
    """descriptors (code, family, i, j, extra) of the rows (rep position, j) of a family"""
    reps = np.asarray(reps, dtype=np.int64)
    d = np.empty((len(reps) * ops.nops, 5), np.int64)
    d[:, 0] = code
    d[:, 1] = FAM_ID[name]
    d[:, 2] = np.repeat(reps, ops.nops)
    d[:, 3] = np.tile(np.arange(ops.nops), len(reps))
    d[:, 4] = extra
    return d


def _collect(eqs):
    """eqs: list of (matrix, descriptors); returns unique rows with their descriptors"""
    E = sp.vstack([e for e, d in eqs]).tocsr()
    E.data[np.abs(E.data) < 1e-10] = 0.0          # rounding noise of cancelled terms
    E.eliminate_zeros()
    D = np.concatenate([d for e, d in eqs])
    E, keep = _unique_rows(E, return_index=True)
    return E, D[keep]


def build_upper(N, bonds, slevel='24', vlevel='13', jmax=4, sing_rows='1', log=print):
    """Relaxation for the lowest singlet level with one free ancilla (vector channel)."""
    t0 = time.time()
    n = N + 1
    anc = N
    from .lattice import automorphisms
    G0 = Group(automorphisms(N, bonds))
    G = extend_group(G0, 1)
    irreps = G0.real_irreps()
    ms = MomentSpace(N, G0, jmax)
    log("upper problem: N=%d, |G|=%d, %d variables (<= %d dimers)" % (N, G0.order, ms.nvar, jmax))
    fm = Forms(ms, G0, free_ancilla=anc)
    prob = Problem()
    prob.kind = 'upper'
    prob.N, prob.n, prob.bonds, prob.ms, prob.group, prob.irreps = N, n, bonds, ms, G, irreps
    prob.opsets = {}
    eqs = []
    fam = {}
    _CTX.update(fm=fm, bonds=bonds, ops=prob.opsets)
    ms.expand(np.array([transposition(N, 0, 1)]))          # compile before forking
    for name, terms in (('S', scalar_ops(N, n, slevel)),
                        ('V', [_vec_terms(n, anc, *v) for v in vector_parts(N, n, vlevel)])):
        if not terms:
            continue
        ops = OpSet(n, terms)
        ops.action(G)
        ops._ginv = G.inv_idx
        prob.opsets[name] = ops
        FM, FK = family_forms(name, ops, log)
        eqs.append((FK - transpose_rows(ops, FK), _desc(EQ_STAT, name, ops, ops.reps)))      # stationarity
        fam[name] = (ops, FM, FK)
        log("  %s: %d operators in %d orbits; forms done at %.1f s (%d distinct permutations so far)"
            % (name, ops.nops, len(ops.reps), time.time() - t0, fm.nperm))
    # singlet conditions  <X (2 sum_j P_kj - (N - 4))> = 0  for X = B_r^T B_j
    tasks = []
    for name in ('S', 'V'):
        if name not in prob.opsets:
            continue
        ops = prob.opsets[name]
        srows = [r for r in ops.reps if (_row_selected(ops, r, sing_rows) if name == 'S' else sing_rows == 'all')]
        if not srows:
            continue
        for k in range(N):
            right = [(2.0, transposition(n, k, j)) for j in range(N) if j != k] + [(-(N - 4.0), np.arange(n))]
            tasks.append((name, 'R', srows, right, True, (EQ_SING, k)))
    eqs += par_forms(tasks)
    log("  singlet conditions (%d tasks) done at %.1f s" % (len(tasks), time.time() - t0))
    NR, prob.null_sets = null_relations(ms, range(N))
    dn = np.zeros((NR.shape[0], 5), np.int64)
    dn[:, 0] = EQ_NULL
    dn[:, 2] = np.arange(NR.shape[0])
    eqs.append((NR, dn))
    E, prob.eq_desc = _collect(eqs)
    prob.Eraw = E
    log("  equalities assembled at %.1f s" % (time.time() - t0))
    m0, Z, En = _reduce_equalities(E, log)
    prob.m0, prob.Z, prob.E = m0, Z, En
    Zext = np.concatenate([m0[:, None], Z], axis=1)
    prob.Zext = Zext
    blocks = []
    prob.bases = {}
    for name in ('S', 'V'):
        if name not in fam:
            continue
        ops, FM, FK = fam[name]
        bases = ops.irrep_bases(G, [np.repeat(D, 1, axis=0) for D in _lift(irreps, G0, G)])
        prob.bases[name] = bases
        TM = block_family(ops, FM, Zext, bases)
        TK = block_family(ops, FK, Zext, bases)
        for q, (tm, tk) in enumerate(zip(TM, TK)):
            if tm is None:
                continue
            blocks.append(Block('N_%s[%d]' % (name, q), tm, meta=dict(fam=name, irrep=q, what='M')))
            if name == 'S':
                blocks.append(Block('K_S[%d]' % q, tk, meta=dict(fam=name, irrep=q, what='K')))
            else:
                blocks.append(Block('K_V-Delta*N_V[%d]' % q, tk, kind='target', TN=tm,
                                    meta=dict(fam=name, irrep=q, what='KD')))
    prob.blocks = blocks
    prob.fam = fam
    prob.slevel, prob.vlevel, prob.sing_rows = slevel, vlevel, sing_rows
    log("  blocks built at %.1f s: sizes %s" % (time.time() - t0, sorted(set(b.m for b in blocks))))
    return prob


def _row_selected(ops, r, sel):
    """which rows X = B_r^T (.) are used for the linear state conditions"""
    nmoved = int((ops.P[r, 0] != np.arange(ops.n)).sum())
    if sel == '1':
        return nmoved == 0
    if sel == '2':
        return nmoved <= 2
    return True


def _lift(irreps, G0, G):
    """irreps of the site group as functions on the extended group (elements ordered site-major)"""
    k = G.order // G0.order
    return [np.repeat(D, k, axis=0) for D in irreps]


def _merge(terms):
    acc = {}
    for c, p in terms:
        k = np.asarray(p, dtype=np.int64).tobytes()
        if k in acc:
            acc[k][0] += c
        else:
            acc[k] = [c, np.asarray(p, dtype=np.int64)]
    return [(c, p) for c, p in acc.values() if c != 0]


def build_lower(N, bonds, slevel='24', wlevel='1', xlevel='13', jmax=4, sing_rows='1', log=print):
    """Relaxation for the lowest triplet level, purified by an ancilla pair (a, b) = (N, N+1):
    the state is a singlet of N+2 spins with P_ab = 1 and H acting on the lattice only.
      '+' operators (symmetric in a, b) keep the lattice spin 1:  K_+ >= 0
      '-' operators (antisymmetric in a, b) take the lattice to spin 0:  K_- + Delta N_- >= 0."""
    t0 = time.time()
    n = N + 2
    a, b = N, N + 1
    from .lattice import automorphisms
    G0 = Group(automorphisms(N, bonds))
    G = extend_group(G0, 2, extra_perms=[(1, 0)])
    irr0 = G0.real_irreps()
    irreps = []
    for D in irr0:
        for s in (1.0, -1.0):
            E = np.repeat(D, 2, axis=0).copy()
            E[1::2] *= s
            irreps.append(E)
    ms = MomentSpace(n, G, jmax, absorb=(a, b))
    log("lower problem: N=%d (+2 ancilla points), |G|=%d, %d variables (<= %d dimers)" % (N, G.order, ms.nvar, jmax))
    fm = Forms(ms, G)
    prob = Problem()
    prob.kind = 'lower'
    prob.N, prob.n, prob.bonds, prob.ms, prob.group, prob.irreps = N, n, bonds, ms, G, irreps
    prob.opsets = {}
    plus = [_merge(t) for t in scalar_ops(N, n, slevel)]
    for v in vector_parts(N, n, wlevel):
        plus.append(_merge(_vec_terms(n, a, *v) + _vec_terms(n, b, *v)))
    minus = []
    for v in vector_parts(N, n, xlevel):
        minus.append(_merge(_vec_terms(n, a, *v) + [(-c, p) for c, p in _vec_terms(n, b, *v)]))
    eqs = []
    fam = {}
    I = np.arange(n)
    pab = transposition(n, a, b)
    _CTX.update(fm=fm, bonds=bonds, ops=prob.opsets)
    ms.expand(np.array([transposition(n, 0, 1)]))          # compile before forking
    tasks = []
    for name, terms in (('P', plus), ('X', minus)):
        if not terms:
            continue
        ops = OpSet(n, terms)
        ops.action(G)
        ops._ginv = G.inv_idx
        prob.opsets[name] = ops
        FM, FK = family_forms(name, ops, log)
        eqs.append((FK - transpose_rows(ops, FK), _desc(EQ_STAT, name, ops, ops.reps)))      # stationarity
        fam[name] = (ops, FM, FK)
        srows = [r for r in ops.reps if (_row_selected(ops, r, sing_rows) if name == 'P' else sing_rows != '1')]
        if srows:
            # the ancilla pair is a triplet
            tasks.append((name, 'R', srows, [(1.0, pab), (-1.0, I)], True, (EQ_PAB, 0)))
            # the whole is a singlet: (2 sum_{j != k} P_kj - (n - 4)) |state> = 0 for every point k
            for k in range(n):
                right = [(2.0, transposition(n, k, j)) for j in range(n) if j != k] + [(-(n - 4.0), I)]
                tasks.append((name, 'R', srows, right, True, (EQ_SING, k)))
        log("  %s: %d operators in %d orbits; forms done at %.1f s (%d distinct permutations so far)"
            % (name, ops.nops, len(ops.reps), time.time() - t0, fm.nperm))
    eqs += par_forms(tasks)
    log("  spin-sector conditions (%d tasks) done at %.1f s" % (len(tasks), time.time() - t0))
    NR, prob.null_sets = null_relations(ms, range(n))
    dn = np.zeros((NR.shape[0], 5), np.int64)
    dn[:, 0] = EQ_NULL
    dn[:, 2] = np.arange(NR.shape[0])
    eqs.append((NR, dn))
    E, prob.eq_desc = _collect(eqs)
    prob.Eraw = E
    log("  equalities assembled at %.1f s" % (time.time() - t0))
    m0, Z, En = _reduce_equalities(E, log)
    prob.m0, prob.Z, prob.E = m0, Z, En
    Zext = np.concatenate([m0[:, None], Z], axis=1)
    prob.Zext = Zext
    blocks = []
    prob.bases = {}
    for name in ('P', 'X'):
        if name not in fam:
            continue
        ops, FM, FK = fam[name]
        bases = ops.irrep_bases(G, irreps)
        prob.bases[name] = bases
        TM = block_family(ops, FM, Zext, bases)
        TK = block_family(ops, FK, Zext, bases)
        for q, (tm, tk) in enumerate(zip(TM, TK)):
            if tm is None:
                continue
            blocks.append(Block('N_%s[%d]' % (name, q), tm, meta=dict(fam=name, irrep=q, what='M')))
            if name == 'P':
                blocks.append(Block('K_+[%d]' % q, tk, meta=dict(fam=name, irrep=q, what='K')))
            else:
                # K_- + Delta N_-  written as  T - Delta * TN
                blocks.append(Block('K_-+Delta*N_-[%d]' % q, tk, kind='target', TN=-tm,
                                    meta=dict(fam=name, irrep=q, what='KD')))
    prob.blocks = blocks
    prob.fam = fam
    log("  blocks built at %.1f s: sizes %s" % (time.time() - t0, sorted(set(b.m for b in blocks))))
    return prob
