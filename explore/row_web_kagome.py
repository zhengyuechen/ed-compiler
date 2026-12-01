#!/usr/bin/env python3
"""Ring of rows on the KAGOME lattice (copy of row_web_local.py with kagome rows; LOG section 72).
Torus of L1 x Ly unit cells; a row holds L1 cells = 3 L1 sites (cell x: A = 3x, B = 3x+1 on the chain, C = 3x+2 the apex).
Bonds inside a row: A_x-B_x, B_x-A_{x+1}, A_x-C_x, B_x-C_x; between rows r and r+1: C_x(r)-A_x(r+1), C_x(r)-B_{x-1}(r+1).
Row translation = one cell (momentum in units of 2 pi / L1).  Row bases (env ROWBASIS): energy, or trimer (joint
eigenvectors of sum_x S^2(triangle x) and sum_x S^2(A_x B_x)).
Usage: row_web_kagome.py L1 Ly kagome [Kx] [--full] [--check] [--estimate]
Original description: Route A, ring of rows, version with LOCAL web moves (no tensors over all rows).
A web on Ly legs is stored as chord multiplicities n[x][y] (non-crossing, sum_y n[x][y] = a_x = 2 S_x).  The action of the
bonds between rows r and r+1 changes (a_r, a_{r+1}) by 0, +-2 each and rewires the web near those two legs only.  By
planarity the coefficients depend only on the bundles of strands at the two legs (their sizes, their cyclic order and
whether the two legs share a partner), so they are computed once per local pattern in a small model (the two legs plus one
leg per bundle) and cached.  Sector: total x-momentum Kx, y-momentum 0, both mirrors even when they are symmetries.
Usage: row_web_local.py Lx Ly [square|triangular] [Kx] [--full] [--check]
  --full   build the whole Kx block (as row_web_engine.py does) instead of one symmetry sector
  --check  compare every local move with the tensor computation over all legs (small Ly only)"""
import sys, os, math, itertools, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

L1, Ly = int(sys.argv[1]), int(sys.argv[2]); tri = False; Lx = 3*L1; NK = L1
assert L1 >= 2 and sys.argv[3] == 'kagome'
Kx = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith('--') else 0
FULL = '--full' in sys.argv; CHECK = '--check' in sys.argv
assert Lx % 2 == 0, 'even row length only (integer row spins: no signs from rotating legs)'
N = Lx*Ly; D = 1 << Lx; t00 = time.time(); rng = np.random.default_rng(7)
bit = lambda s, i: (s >> i) & 1
log = lambda *a: print('#', *a, file=sys.stderr, flush=True)

# ================================================================ rows (2^Lx states, done once)
A_ = lambda x: 3*(x % L1); B_ = lambda x: 3*(x % L1)+1; C_ = lambda x: 3*(x % L1)+2
ROWBONDS = [b for x in range(L1) for b in ((A_(x), B_(x)), (B_(x), A_(x+1)), (A_(x), C_(x)), (B_(x), C_(x)))]
UPBONDS = [(C_(x), A_(x)) for x in range(L1)]+[(C_(x), B_(x-1)) for x in range(L1)]      # (site of row r, site of row r+1)
MIRROR = {}
for x in range(L1):
    MIRROR[A_(x)] = B_(-x); MIRROR[B_(x)] = A_(-x); MIRROR[C_(x)] = C_(-x)
Sp = np.zeros((D, D)); T = np.zeros((D, D)); Hrow = np.zeros((D, D)); Px = np.zeros((D, D))
for s in range(D):
    t = 0; u = 0
    for i in range(Lx):
        if not bit(s, i):
            Sp[s | (1 << i), s] += 1
        else:
            t |= 1 << ((i+3) % Lx); u |= 1 << MIRROR[i]
    T[t, s] = 1; Px[u, s] = 1
    for i, j in ROWBONDS:
        if bit(s, i) == bit(s, j):
            Hrow[s, s] += 0.25
        else:
            Hrow[s, s] -= 0.25; Hrow[s ^ ((1 << i) | (1 << j)), s] += 0.5
Sm = Sp.T; nup = np.array([bin(s).count('1') for s in range(D)])
c1, c2 = rng.standard_normal(2)
ROWBASIS = os.environ.get('ROWBASIS', 'energy')                 # 'energy': eigenvectors of the row Hamiltonian; 'dimer': of D = sum of swaps of opposite sites
def _exch(pairs):                                                 # sum of S_i.S_j over the pairs
    M = np.zeros((D, D))
    for s_ in range(D):
        for i, jj in pairs:
            if bit(s_, i) == bit(s_, jj):
                M[s_, s_] += 0.25
            else:
                M[s_, s_] -= 0.25; M[s_ ^ ((1 << i) | (1 << jj)), s_] += 0.5
    return M
if ROWBASIS == 'trimer':                                         # S^2 of every up triangle and of its A-B pair (both sums commute with T)
    Q1 = _exch([b for x in range(L1) for b in ((A_(x), B_(x)), (A_(x), C_(x)), (B_(x), C_(x)))]); Q2 = _exch([(A_(x), B_(x)) for x in range(L1)])
    c0 = rng.standard_normal()
    Agen = Q1+c0*Q2+0.37*c1*(T+T.T)/2+0.37*c2*(T-T.T)/(2j)
else:
    Agen = Hrow+c1*(T+T.T)/2+c2*(T-T.T)/(2j)
spins = []; mk = {}; mE = {}; U = []; pos = {}
for a in range(0, Lx+1, 2):
    idx = np.nonzero(nup == (Lx+a)//2)[0]
    u, sv, vh = np.linalg.svd(Sp[:, idx])
    null = vh[np.sum(sv > 1e-9):].conj().T
    if null.shape[1] == 0:
        continue
    Q = np.zeros((D, null.shape[1]), complex); Q[idx] = null
    w, v = np.linalg.eigh(Q.conj().T @ Agen @ Q)
    spins.append(a); mk[a] = []; mE[a] = []
    for c in range(v.shape[1]):
        hw = Q @ v[:, c]
        mk[a].append(int(round(np.angle(np.vdot(hw, T @ hw))/(2*math.pi/NK))) % NK); mE[a].append(float(np.vdot(hw, Hrow @ hw).real))
        pos[(a, c)] = len(U); S = a/2; cur = hw
        for d in range(a+1):
            U.append(cur)
            if d < a:
                M = S-d
                cur = Sm @ cur/math.sqrt(S*(S+1)-M*(M-1))
U = np.stack(U, axis=1); assert np.allclose(U.conj().T @ U, np.eye(D), atol=1e-9)
mult = {a: len(mk[a]) for a in spins}
HOFF = {}                                                        # row Hamiltonian between different multiplets of the same spin and momentum
for a in spins:
    lst = []
    for i in range(mult[a]):
        for i2 in range(mult[a]):
            if i2 != i:
                val = np.vdot(U[:, pos[(a, i2)]], Hrow @ U[:, pos[(a, i)]])
                if abs(val) > 1e-10:
                    assert mk[a][i] == mk[a][i2]
                    lst.append((i2, i, val))
    HOFF[a] = lst
ops = []
for x in range(Lx):
    spx = np.zeros((D, D))
    for s in range(D):
        if not bit(s, x):
            spx[s | (1 << x), s] = 1
    ops.append([U.conj().T @ o @ U for o in ((spx+spx.T)/2, (spx-spx.T)/(2j), np.diag([0.5 if bit(s, x) else -0.5 for s in range(D)]))])
tau = {}; rho = {}; werr = 0.0
for a in spins:
    for a2 in spins:
        if abs(a2-a) > 2 or (a == 0 and a2 == 0):
            continue
        R = np.zeros((Lx, mult[a2], mult[a]), complex)
        for i2 in range(mult[a2]):
            for i in range(mult[a]):
                for x in range(Lx):
                    blk = np.stack([ops[x][al][pos[(a2, i2)]:pos[(a2, i2)]+a2+1, pos[(a, i)]:pos[(a, i)]+a+1] for al in range(3)])
                    if (a, a2) not in tau and np.linalg.norm(blk) > 1e-8:
                        tau[(a, a2)] = blk/np.linalg.norm(blk)
                    if (a, a2) in tau:
                        r_ = np.vdot(tau[(a, a2)], blk); R[x, i2, i] = r_
                        werr = max(werr, float(np.linalg.norm(blk-r_*tau[(a, a2)])))
        if (a, a2) in tau:
            R[np.abs(R) < 1e-11] = 0; rho[(a, a2)] = R
Pm = U.conj().T @ Px @ U; ibar = {}; iphase = {}
for a in spins:
    ibar[a] = np.zeros(mult[a], np.int64); iphase[a] = np.zeros(mult[a], complex)
    for i in range(mult[a]):
        col = Pm[:, pos[(a, i)]]; j = int(np.argmax(np.abs(col)))
        assert abs(abs(col[j])-1) < 1e-8
        ibar[a][i] = [i2 for i2 in range(mult[a]) if pos[(a, i2)] == j][0]; iphase[a][i] = col[j]
rowpsi = {}                                                      # psi(a, i) with psi^2 = gamma / (reflection phase): removes the phase of a mirror-symmetrised label
for a in spins:
    rowpsi[a] = np.zeros(mult[a], complex)
    for i in range(mult[a]):
        gam = np.vdot(U[:, pos[(a, int(ibar[a][i]))]], np.conj(U[:, pos[(a, i)]]))
        assert abs(abs(gam)-1) < 1e-8, 'complex conjugation does not map the multiplet to its mirror partner'
        rowpsi[a][i] = np.exp(0.5j*np.angle(gam/iphase[a][i]))
log(f'rows: multiplets {mult}, Wigner-Eckart residual {werr:.1e}')

def pair_amplitudes(a, b, a2, b2):
    if (a, a2) not in rho or (b, b2) not in rho:
        return None
    ra, rb = rho[(a, a2)], rho[(b, b2)]
    g = sum(np.einsum('pi,qj->pqij', ra[i], rb[j]) for i, j in UPBONDS)
    g[np.abs(g) < 1e-10] = 0
    return g if np.any(g) else None
GAMP = {(a, b, a2, b2): pair_amplitudes(a, b, a2, b2) for a in spins for b in spins for a2 in spins for b2 in spins}
GAMP = {k: v for k, v in GAMP.items() if v is not None}

# ================================================================ webs
def stack_matching(avec, cvec):
    """Non-crossing matching with cvec[x] closers followed by avec[x]-cvec[x] openers at leg x; returns pairs of points."""
    stack = []; pairs = []; p = 0
    for a, c in zip(avec, cvec):
        for _ in range(c):
            pairs.append((stack.pop(), p)); p += 1
        for _ in range(a-c):
            stack.append(p); p += 1
    assert not stack
    return tuple(sorted(pairs))

def chords_of(avec, cvec):
    grp = [x for x, a in enumerate(avec) for _ in range(a)]
    n = {}
    for p, q in stack_matching(avec, cvec):
        key = (grp[p], grp[q]); n[key] = n.get(key, 0)+1
    return n

def closers_of(L, n):
    c = [0]*L
    for (x, y), m in n.items():
        c[max(x, y)] += m
    return tuple(c)

def web_tensor(avec, match):
    grp = [r for r, a in enumerate(avec) for _ in range(a)]
    Wt = np.zeros([a+1 for a in avec])
    for o in itertools.product((0, 1), repeat=len(match)):
        d = [0]*len(avec); sign = 1
        for (p, q), b in zip(match, o):
            d[grp[q] if b == 0 else grp[p]] += 1
            sign = -sign if b else sign
        Wt[tuple(d)] += sign
    for r, a in enumerate(avec):
        shape = [1]*len(avec); shape[r] = a+1
        Wt = Wt*np.array([1/math.sqrt(math.comb(a, d)) for d in range(a+1)]).reshape(shape)
    return Wt

def all_paths(avec):
    """All closer vectors of webs on the legs avec."""
    L = len(avec); res = []
    suffix = [sum(avec[x:]) for x in range(L+1)]
    def rec(x, h, cur):
        if x == L:
            if h == 0:
                res.append(tuple(cur))
            return
        for c in range(0, min(h, avec[x])+1):
            h2 = h+avec[x]-2*c
            if h2 <= suffix[x+1]:
                cur.append(c); rec(x+1, h2, cur); cur.pop()
    rec(0, 0, [])
    return res

MODEL = {}; TENS = {}
def model_tensors(tup):
    if tup not in TENS:
        paths = all_paths(tup)
        tens = np.stack([web_tensor(tup, stack_matching(tup, c)).reshape(-1) for c in paths], axis=1) if paths else np.zeros((math.prod(a+1 for a in tup), 0))
        TENS[tup] = (paths, tens, np.linalg.pinv(tens) if paths else None)
    return TENS[tup]

def intertwine(tup, cvec, x, y, a2, b2):
    """Coefficients of  sum_alpha tau_alpha(leg x) tau_alpha(leg y) |web>  on the webs of the new tuple: list of (closers', coefficient)."""
    paths, tens, _ = model_tensors(tup)
    X = tens[:, paths.index(tuple(cvec))].reshape([a+1 for a in tup])
    out = 0
    for al in range(3):
        Y = np.tensordot(X, tau[(tup[x], a2)][al], axes=([x], [1])); Y = np.moveaxis(Y, -1, x)
        Y = np.tensordot(Y, tau[(tup[y], b2)][al], axes=([y], [1])); Y = np.moveaxis(Y, -1, y)
        out = out+Y
    new = list(tup); new[x] = a2; new[y] = b2; new = tuple(new)
    paths2, tens2, pinv2 = model_tensors(new)
    if not paths2:
        assert np.max(np.abs(out)) < 1e-9
        return new, []
    co = pinv2 @ out.reshape(-1)
    assert np.max(np.abs(tens2 @ co-out.reshape(-1))) < 1e-8
    return new, [(paths2[j], complex(co[j])) for j in np.nonzero(np.abs(co) > 1e-10)[0]]

def local_move(a, b, a2, b2, nd, sig, th, shared):
    """Model: leg 0 (a strands), leg 1 (b strands), then one leg per bundle of leg 1 (sizes sig, nearest first) and per bundle of
    leg 0 (sizes th, in the same cyclic order); `shared`: the last bundle of leg 1 and the first of leg 0 end on the same leg.
    Returns list of (coefficient, chords among model legs)."""
    key = (a, b, a2, b2, nd, sig, th, shared)
    if key not in MODEL:
        far = list(sig)+list(th)
        if shared:
            far = list(sig[:-1])+[sig[-1]+th[0]]+list(th[1:])
        tup = (a, b)+tuple(far)
        n = {}
        if nd:
            n[(0, 1)] = nd
        for j, m in enumerate(sig):
            n[(1, 2+j)] = m
        off = 2+len(sig)-(1 if shared else 0)
        for i, m in enumerate(th):
            n[(0, off+i)] = m
        new, terms = intertwine(tup, closers_of(len(tup), n), 0, 1, a2, b2)
        MODEL[key] = [(co, chords_of(new, c)) for c, co in terms]
    return MODEL[key]

def apply_move(avec, n, r, a2, b2):
    """Bonds between legs r and r+1 (cyclic) with a_r -> a2, a_{r+1} -> b2: list of (new avec, new chords, coefficient)."""
    L = len(avec); s = (r+1) % L
    get = lambda x, y: n.get((min(x, y), max(x, y)), 0)
    order = [(s+1+j) % L for j in range(L-2)]                     # the other legs, going on from leg r+1
    sig_l = [(x, get(s, x)) for x in order if get(s, x)]; th_l = [(x, get(r, x)) for x in order if get(r, x)]
    shared = bool(sig_l and th_l and sig_l[-1][0] == th_l[0][0])
    terms = local_move(avec[r], avec[s], a2, b2, get(r, s), tuple(m for _, m in sig_l), tuple(m for _, m in th_l), shared)
    if not terms:
        return []
    legs = [r, s]+[x for x, _ in sig_l]+[x for x, _ in th_l[(1 if shared else 0):]]
    base = {k: m for k, m in n.items() if r not in k and s not in k}
    new_avec = list(avec); new_avec[r] = a2; new_avec[s] = b2; new_avec = tuple(new_avec)
    res = []
    for co, ch in terms:
        n2 = dict(base)
        for (x, y), m in ch.items():
            X, Y = legs[x], legs[y]; k = (min(X, Y), max(X, Y)); n2[k] = n2.get(k, 0)+m
        res.append((new_avec, n2, co))
    return res

# ================================================================ classes = (row spins, web); labels = class x row multiplets with momentum Kx
classes = []; cid = {}; by_tuple = {}
for avec in itertools.product(spins, repeat=Ly):
    ps = all_paths(avec)
    if ps:
        by_tuple[avec] = []
        for c in ps:
            cid[(avec, c)] = len(classes); by_tuple[avec].append(len(classes)); classes.append((avec, c))
ncl = len(classes)
keep = {}; nkeep = {}
for avec in by_tuple:
    dims = [mult[a] for a in avec]; ks = np.zeros(dims, np.int64)
    for r, a in enumerate(avec):
        shape = [1]*Ly; shape[r] = dims[r]; ks = ks+np.array(mk[a]).reshape(shape)
    ok = (ks.reshape(-1) % NK) == Kx
    comp = np.full(ok.size, -1, np.int64); comp[ok] = np.arange(ok.sum()); keep[avec] = comp; nkeep[avec] = int(ok.sum())
KIDX = {}
def kept(avec):
    if avec not in KIDX:
        KIDX[avec] = np.nonzero(keep[avec] >= 0)[0]
    return KIDX[avec]
coff = np.zeros(ncl+1, np.int64)
for q, (avec, c) in enumerate(classes):
    coff[q+1] = coff[q]+nkeep[avec]
dim = int(coff[-1]); cat = math.comb(N, N//2)//(N//2+1)
nall = sum(math.prod(mult[a] for a in avec) for avec, c in classes)
log(f'webs: {len(by_tuple)} spin tuples, {ncl} classes, labels {nall} (Catalan {cat}), Kx = {Kx}: {dim}, {time.time()-t00:.1f} s')
assert nall == cat

# web part of the Hamiltonian: for every class, pair of rows and spin change, the target classes
t1 = time.time(); WT = {}
for q, (avec, c) in enumerate(classes):
    n = chords_of(avec, c)
    for r in range(Ly):
        s = (r+1) % Ly
        if Ly == 2 and r == 1:
            continue
        for a2 in spins:
            for b2 in spins:
                if (avec[r], avec[s], a2, b2) not in GAMP:
                    continue
                lst = [(cid[(na, closers_of(Ly, n2))], co) for na, n2, co in apply_move(avec, n, r, a2, b2)]
                if lst:
                    WT[(q, r, a2, b2)] = lst
log(f'web moves: {sum(len(v) for v in WT.values())} entries, {len(MODEL)} local patterns, {time.time()-t1:.1f} s')

if CHECK:                                                        # every move against the computation with all legs
    worst = 0.0
    for (q, r, a2, b2), lst in WT.items():
        avec, c = classes[q]
        new, ref = intertwine(avec, c, r, (r+1) % Ly, a2, b2)
        d1 = {cid[(new, cc)]: co for cc, co in ref}; d2 = dict(lst)
        worst = max(worst, max(abs(d1.get(k, 0)-d2.get(k, 0)) for k in set(d1) | set(d2)))
    log(f'check against all-leg tensors: largest difference {worst:.1e}')
    assert worst < 1e-8

# ================================================================ symmetry: y-translation and mirrors on labels
def class_map(axes):
    """Class q -> class and sign when new leg x carries old leg axes[x].  A strand changes sign when the order of its two
    end legs is reversed (the singlet is antisymmetric); with integer row spins a rotation gives +1, a mirror (-1)^(strands)."""
    inv = {old: newx for newx, old in enumerate(axes)}; out = np.zeros(ncl, np.int64); sgn = np.ones(ncl)
    for q, (avec, c) in enumerate(classes):
        n = chords_of(avec, c)
        n2 = {}; flips = 0
        for (x, y), m in n.items():
            X, Y = inv[x], inv[y]
            if X > Y:
                flips += m
            n2[(min(X, Y), max(X, Y))] = m
        out[q] = cid[(tuple(avec[o] for o in axes), closers_of(Ly, n2))]; sgn[q] = -1.0 if flips % 2 else 1.0
    return out, sgn

def unpack(lab):
    q = np.searchsorted(coff, lab, side='right')-1
    return q, lab-coff[q]

def groups(lab):
    """Positions of the labels grouped by class: yields (class, positions) with one sort instead of one scan per class."""
    q, loc = unpack(lab)
    order = np.argsort(q, kind='stable'); qs = q[order]
    cut = np.concatenate(([0], np.flatnonzero(np.diff(qs))+1, [len(qs)]))
    for a_, b_ in zip(cut[:-1], cut[1:]):
        if b_ > a_:
            yield int(qs[a_]), order[a_:b_], loc

def act(lab, axes, cmap, reflect):
    """Image labels and phases under a leg permutation (axes) optionally preceded by the row reflection x -> -x."""
    out = np.zeros_like(lab); ph = np.ones(len(lab), complex)
    for qq, sel, loc in groups(lab):
        avec = classes[qq][0]; dims = [mult[a] for a in avec]
        flat = kept(avec)[loc[sel]]
        I = list(np.unravel_index(flat, dims)) if Ly > 0 else []
        if reflect:
            f = np.ones(len(sel), complex)
            for r, a in enumerate(avec):
                f = f*iphase[a][I[r]]; I[r] = ibar[a][I[r]]
            ph[sel] = f
        new = tuple(avec[o] for o in axes); ndims = [mult[a] for a in new]
        f2 = np.ravel_multi_index(tuple(I[o] for o in axes), ndims)
        out[sel] = coff[cmap[0][qq]]+keep[new][f2]; ph[sel] *= cmap[1][qq]
    return out, ph

def columns(labs):
    """Images of H on the given labels: (row label, column position, value) arrays plus the diagonal."""
    rows_, cols_, vals_ = [], [], []; diag = np.zeros(len(labs))
    for qq, sel, loc in groups(labs):
        avec = classes[qq][0]; dims = [mult[a] for a in avec]
        flat = kept(avec)[loc[sel]]
        I = np.array(np.unravel_index(flat, dims)).reshape(Ly, -1)
        for r, a in enumerate(avec):
            diag[sel] += np.array(mE[a])[I[r]]
        strides = [math.prod(dims[x+1:]) for x in range(Ly)]
        for r, a in enumerate(avec):                             # row Hamiltonian, off-diagonal in the multiplet index (not in the 'energy' basis)
            for i2, i1, val in HOFF[a]:
                m_ = np.nonzero(I[r] == i1)[0]
                if len(m_):
                    ct = keep[avec][flat[m_]+(i2-i1)*strides[r]]; assert np.all(ct >= 0)
                    rows_.append(coff[qq]+ct); cols_.append(sel[m_]); vals_.append(np.full(len(m_), val))
        for r in range(Ly):
            s = (r+1) % Ly
            for a2 in spins:
                for b2 in spins:
                    lst = WT.get((qq, r, a2, b2))
                    if not lst:
                        continue
                    g = GAMP[(avec[r], avec[s], a2, b2)]          # [i', j', i, j]
                    new = list(avec); new[r] = a2; new[s] = b2; new = tuple(new)
                    ndims = [mult[x] for x in new]; nstr = [math.prod(ndims[x+1:]) for x in range(Ly)]
                    gsub = g[:, :, I[r], I[s]]                    # [i', j', label]
                    ip, jp, li = np.nonzero(gsub)
                    if len(li) == 0:
                        continue
                    restflat = flat[li]-I[r][li]*strides[r]-I[s][li]*strides[s]
                    # re-express the other rows' indices with the new strides
                    tgt = ip*nstr[r]+jp*nstr[s]
                    for x in range(Ly):
                        if x != r and x != s:
                            tgt = tgt+I[x][li]*nstr[x]
                    ct = keep[new][tgt]; assert np.all(ct >= 0)
                    gv = gsub[ip, jp, li]
                    for q2, co in lst:
                        rows_.append(coff[q2]+ct); cols_.append(sel[li]); vals_.append(gv*co)
    return np.concatenate(rows_), np.concatenate(cols_), np.concatenate(vals_), diag

out = dict(Lx=Lx, Ly=Ly, N=N, lattice='kagome', Kx=Kx, row_basis=ROWBASIS, row_h_offdiag=sum(len(v) for v in HOFF.values()), site_pairs=int(sum(np.any(np.abs(R) > 0, axis=0).sum() for R in rho.values())), row_multiplets={a/2: m for a, m in mult.items()},
           singlet_dim=cat, kx_dim=dim, classes=ncl, local_patterns=len(MODEL), seconds_tables=time.time()-t00)
if '--estimate' in sys.argv:                                     # non-zeros per column from a random sample of labels (no matrix)
    smp = np.sort(rng.choice(dim, min(dim, 20000), replace=False))
    rr, cc, vv, dg = columns(smp)
    per = np.bincount(cc, minlength=len(smp))+1
    out.update(estimate=dict(sample=len(smp), nnz_per_column_mean=float(per.mean()), nnz_per_column_max=int(per.max()),
                             web_moves=sum(len(v) for v in WT.values())))
elif FULL:
    labs = np.arange(dim)
    rr, cc, vv, dg = columns(labs)
    C = (sp.coo_matrix((vv, (rr, cc)), shape=(dim, dim)).tocsr()+sp.diags(dg)).tocsr()
    C.data[np.abs(C.data) < 1e-10] = 0; C.eliminate_zeros()
    ev = np.sort_complex(sla.eigs(C, k=4, which='SR', tol=1e-12, ncv=60)[0]) if dim > 400 else np.sort_complex(np.linalg.eigvals(C.toarray()))
    out.update(nnz_per_column_mean=float(C.nnz/dim), lowest=[float(e.real) for e in ev[:4]], max_imag=float(np.max(np.abs(ev.imag))))
else:
    ts = time.time()
    ident = list(range(Ly)); rot = [(x-1) % Ly for x in range(Ly)]; mir = [(-x) % Ly for x in range(Ly)]
    cm_rot = class_map(rot); cm_mir = class_map(mir); cm_id = (np.arange(ncl), np.ones(ncl))
    labs = np.arange(dim)
    # which mirrors are symmetries: test on the columns of a sample of labels
    def commutes(axes, cmap, reflect):
        smp = rng.choice(dim, min(dim, 200), replace=False)
        img, ph = act(smp, axes, cmap, reflect)
        r1, c1_, v1, d1 = columns(smp); r2, c2_, v2, d2 = columns(img)
        g1, p1 = act(r1, axes, cmap, reflect)
        A1 = sp.coo_matrix((v1*p1, (g1, c1_)), shape=(dim, len(smp))).tocsc(); A2 = sp.coo_matrix((v2*ph[c2_], (r2, c2_)), shape=(dim, len(smp))).tocsc()
        return float(abs(A1-A2).max()) < 1e-9 and float(np.max(np.abs(d1-d2))) < 1e-9
    assert commutes(rot, cm_rot, False)
    both = commutes(mir, cm_mir, False) and commutes(ident, cm_id, True)
    prodm = (not both) and commutes(mir, cm_mir, True)            # kagome rows: possibly no mirror at all (translations only)
    # group elements = rotations x mirror combinations, generated on the fly (nothing of size |G| x dim is stored).
    # One-dimensional characters: chi(T_y^n M_y^p M_x^q) = exp(2 pi i ky n / Ly) py^p px^q  (env KY, PY, PX; default trivial).
    ky = int(os.environ.get('KY', 0)) % Ly; py_ = int(os.environ.get('PY', 1)); px_ = int(os.environ.get('PX', 1))
    real_ky = (2*ky) % Ly == 0                                    # the leg mirror maps ky -> -ky
    comp2 = lambda g2, g1: (g2[0][g1[0]], g2[1][g1[0]]*g1[1])     # apply g1 first
    base = [((labs, np.ones(dim, complex)), 1.0)]
    if both:
        gx = act(labs, ident, cm_id, True); base.append((gx, px_))
        if real_ky:
            gy = act(labs, mir, cm_mir, False); base += [(gy, py_), (comp2(gy, gx), py_*px_)]
    elif real_ky and prodm:
        base.append((act(labs, mir, cm_mir, True), py_*px_))
    rotg = act(labs, rot, cm_rot, False)
    ngroup = len(base)*Ly
    rep = labs.copy()
    for g, ch in base:
        cur = g[0]
        for nrot in range(Ly):
            np.minimum(rep, cur, out=rep); cur = rotg[0][cur]
    reps = np.nonzero(rep == labs)[0]
    fac = np.zeros(dim, complex); srep = np.zeros(len(reps), complex)   # |l~> = fac[l] |rep(l)~>; s = coefficient of the representative in |rep~>
    for g, ch in base:
        cp_, cph = g[0][reps], g[1][reps]
        for nrot in range(Ly):
            chi = ch*np.exp(2j*math.pi*ky*nrot/Ly)
            fac[cp_] = chi/cph                                    # h |rep> = cph |l'>  ->  |l'~> = chi(h) / cph |rep~>
            stab = cp_ == reps; srep[stab] += np.conj(chi)*cph[stab]
            cph = rotg[1][cp_]*cph; cp_ = rotg[0][cp_]
    del base
    good = np.abs(srep) > 1e-9; reps = reps[good]
    newidx = np.full(dim, -1, np.int64); newidx[reps] = np.arange(len(reps))
    t_sym = time.time()-ts; ts = time.time()
    CH = int(os.environ.get('CHUNK', 400000)); blocks = []; dgs = []
    for c0 in range(0, len(reps), CH):
        rr, cc, vv, dg = columns(reps[c0:c0+CH])
        ri = newidx[rep[rr]]; okm = ri >= 0
        blk = sp.coo_matrix(((vv*fac[rr])[okm], (ri[okm], cc[okm])), shape=(len(reps), len(dg))).tocsc()
        blk.data[np.abs(blk.data) < 1e-10] = 0; blk.eliminate_zeros(); blocks.append(blk); dgs.append(dg)
        if len(reps) > CH:
            log(f'columns {c0+len(dg)}/{len(reps)}, {time.time()-ts:.0f} s')
        del rr, cc, vv, ri, okm
    Cg = (sp.hstack(blocks, format='csc')+sp.diags(np.concatenate(dgs))).tocsr(); del blocks
    t_build = time.time()-ts; ts = time.time()
    nd = len(reps)
    nd = len(reps)
    made_real = False; imag_left = None
    Cg.sort_indices(); xc = rng.standard_normal(nd)+1j*rng.standard_normal(nd); yc = Cg @ xc; tm = time.time()
    for _ in range(30):
        yc = Cg @ xc
    t_matvec_complex = (time.time()-tm)/30
    if both and Kx in (0, NK//2):                                  # every symmetrised label is a real vector times a phase: absorb it
        Dg = np.ones(nd, complex)
        for qq, sel, loc in groups(reps):
            avec = classes[qq][0]; dims = [mult[a] for a in avec]
            I = np.array(np.unravel_index(kept(avec)[loc[sel]], dims)).reshape(Ly, -1); f = np.ones(len(sel), complex)
            for r, a in enumerate(avec):
                f = f*rowpsi[a][I[r]]
            Dg[sel] = f
        Cr = (sp.diags(1/Dg) @ Cg @ sp.diags(Dg)).tocsr()
        imag_left = float(np.max(np.abs(Cr.data.imag))) if Cr.nnz else 0.0
        if imag_left < 1e-9:
            Cg = Cr.real.tocsr(); Cg.sort_indices(); made_real = True
    log(f'sector matrix: dimension {nd}, {Cg.nnz} non-zeros, {t_build:.0f} s, real: {made_real} (largest imaginary part {imag_left})')
    if os.environ.get('SAVE'):
        np.savez(os.environ['SAVE'], data=Cg.data, indices=Cg.indices, indptr=Cg.indptr, n=nd)
    xv = rng.standard_normal(nd) if made_real else rng.standard_normal(nd)+1j*rng.standard_normal(nd); tm = time.time()
    yv = Cg @ xv; tm = time.time()
    for _ in range(30):
        yv = Cg @ xv
    t_matvec = (time.time()-tm)/30
    ev = np.sort_complex(sla.eigs(Cg, k=int(os.environ.get('NEV', 4)), which='SR', tol=float(os.environ.get('TOL', 1e-12)), ncv=int(os.environ.get('NCV', 40)))[0]) if nd > 400 else np.sort_complex(np.linalg.eigvals(Cg.toarray()))
    out.update(sector=dict(ky=ky, py=py_, px=px_, group=ngroup, mirrors='both' if both else 'product only', dim=int(nd), nnz=int(Cg.nnz), nnz_per_column_mean=float(Cg.nnz/nd),
                           nnz_per_column_max=int(np.diff(Cg.tocsc().indptr).max()), lowest=[float(e.real) for e in ev[:4]],
                           max_imag=float(np.max(np.abs(ev.imag))), real=made_real, imag_left=imag_left, matrix_bytes=int(Cg.data.nbytes+Cg.indices.nbytes+Cg.indptr.nbytes), seconds_matvec=t_matvec, seconds_matvec_complex=t_matvec_complex, seconds_symmetry=t_sym, seconds_build=t_build, seconds_eigs=time.time()-ts))
out['seconds'] = time.time()-t00
print(json.dumps(out), flush=True)
