#!/usr/bin/env python3
"""Route A, search 8b: the 'ring of rows' singlet basis as a label-level engine (no vectors on spin configurations).
Basis label: for every row r a multiplet (a_r = 2 S_r, i_r) and one planar web w coupling the row spins to a singlet.
  H = sum_r E_row(a_r, i_r)                                  (rows are diagonalised once: 2^Lx states)
    + sum_r sum_{transitions} g[(a_r i_r, a_{r+1} i_{r+1}) -> (a'_r i'_r, a'_{r+1} i'_{r+1})] * W[w' <- w]
g comes from the reduced matrix elements of the site spins of two rows (row momentum is conserved in the sum over x);
W is the matrix, in the web bases, of the canonical intertwiner  sum_alpha tau_alpha (x) tau_alpha  acting on two
adjacent legs (computed here numerically from small tensors; adjacent legs only, so it is local).
The total x-momentum is a selection rule (labels with sum k_r = K); y-translation permutes labels (not used here).
Usage: row_web_engine.py Lx Ly [square|triangular] [Kx]"""
import sys, os, math, itertools, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); tri = len(sys.argv) > 3 and sys.argv[3] == 'triangular'
Kx = int(sys.argv[4]) if len(sys.argv) > 4 else 0
N = Lx*Ly; D = 1 << Lx; t00 = time.time(); rng = np.random.default_rng(7)
bit = lambda s, i: (s >> i) & 1

# ---------------------------------------------------------------- rows
def site_ops(x):
    sx = np.zeros((D, D), complex); sy = np.zeros((D, D), complex); sz = np.zeros((D, D), complex)
    for s in range(D):
        f = s ^ (1 << x)
        sx[f, s] = 0.5; sy[f, s] = 0.5j if bit(s, x) == 0 else -0.5j          # bit 1 = up: S^y |down> = (i/2)|up> ... sign fixed by S^+ below
        sz[s, s] = 0.5 if bit(s, x) else -0.5
    return [sx, sy, sz]
Sp = np.zeros((D, D)); T = np.zeros((D, D)); Hrow = np.zeros((D, D))
for s in range(D):
    for i in range(Lx):
        if not bit(s, i):
            Sp[s | (1 << i), s] += 1
    t = 0
    for i in range(Lx):
        if bit(s, i):
            t |= 1 << ((i+1) % Lx)
    T[t, s] = 1
    for i in range(Lx if Lx > 2 else 1):
        j = (i+1) % Lx
        if bit(s, i) == bit(s, j):
            Hrow[s, s] += 0.25
        else:
            Hrow[s, s] -= 0.25; Hrow[s ^ ((1 << i) | (1 << j)), s] += 0.5
Sm = Sp.T; nup = np.array([bin(s).count('1') for s in range(D)])
c1, c2 = rng.standard_normal(2)
Agen = Hrow+c1*(T+T.T)/2+c2*(T-T.T)/(2j)
spins = []; mk = {}; mE = {}; U = []; pos = {}                    # per a: momenta, energies; U columns |a, i, d>; pos[(a, i)] = first column
for a in range(Lx % 2, Lx+1, 2):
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
        mk[a].append(int(round(np.angle(np.vdot(hw, T @ hw))/(2*math.pi/Lx))) % Lx); mE[a].append(float(np.vdot(hw, Hrow @ hw).real))
        pos[(a, c)] = len(U); S = a/2; cur = hw
        for d in range(a+1):
            U.append(cur)
            if d < a:
                M = S-d
                cur = Sm @ cur/math.sqrt(S*(S+1)-M*(M-1))
U = np.stack(U, axis=1); assert U.shape == (D, D) and np.allclose(U.conj().T @ U, np.eye(D), atol=1e-9)
mult = {a: len(mk[a]) for a in spins}
# S^+ = S^x + i S^y must raise: fix the sign convention of S^y from Sp
ops = []
for x in range(Lx):
    sx, sy, sz = site_ops(x)
    spx = np.zeros((D, D));
    for s in range(D):
        if not bit(s, x):
            spx[s | (1 << x), s] = 1
    sy = (spx-spx.T)/(2j); sx = (spx+spx.T)/2
    ops.append([U.conj().T @ o @ U for o in (sx, sy, sz)])
# reduced elements rho_x[(a', i'), (a, i)] relative to fixed tensors tau[(a, a')] (three (a'+1) x (a+1) matrices)
tau = {}; rho = {}                                               # rho[(a, a')] : array [Lx, m_a', m_a]
werr = 0.0
for a in spins:
    for a2 in spins:
        if abs(a2-a) > 2 or (a == 0 and a2 == 0):
            continue
        R = np.zeros((Lx, mult[a2], mult[a]), complex)
        for i2 in range(mult[a2]):
            for i in range(mult[a]):
                for x in range(Lx):
                    blk = np.stack([ops[x][al][pos[(a2, i2)]:pos[(a2, i2)]+a2+1, pos[(a, i)]:pos[(a, i)]+a+1] for al in range(3)])
                    if (a, a2) not in tau:
                        nb = np.linalg.norm(blk)
                        if nb > 1e-8:
                            tau[(a, a2)] = blk/nb
                    if (a, a2) in tau:
                        t_ = tau[(a, a2)]; r_ = np.vdot(t_, blk); R[x, i2, i] = r_
                        werr = max(werr, float(np.linalg.norm(blk-r_*t_)))
        if (a, a2) in tau:
            R[np.abs(R) < 1e-11] = 0; rho[(a, a2)] = R
print(f'# rows: multiplets {mult}, Wigner-Eckart residual {werr:.1e}', file=sys.stderr, flush=True)

def pair_amplitudes(a, b, a2, b2):
    """g[i', j', i, j] for the bonds between a row (a, i) and the next row (b, j)."""
    if (a, a2) not in rho or (b, b2) not in rho:
        return None
    Ra, Rb = rho[(a, a2)], rho[(b, b2)]
    g = np.einsum('xpi,xqj->pqij', Ra, Rb)
    if tri:
        g = g+np.einsum('xpi,xqj->pqij', Ra, np.roll(Rb, -1, axis=0))
    g[np.abs(g) < 1e-10] = 0
    return g if np.any(g) else None

# ---------------------------------------------------------------- webs
def matchings(pts, grp):
    if not pts:
        yield ()
        return
    p0 = pts[0]
    for j in range(1, len(pts), 2):
        if grp[pts[j]] == grp[p0]:
            continue
        for inner in matchings(pts[1:j], grp):
            for outer in matchings(pts[j+1:], grp):
                yield ((p0, pts[j]),)+inner+outer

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

tuples = {}                                                      # avec -> dict(webs, tens [nw, prod(a+1)], pinv)
for avec in itertools.product(spins, repeat=Ly):
    if sum(avec) % 2:
        continue
    grp = [r for r, a in enumerate(avec) for _ in range(a)]
    webs = list(matchings(list(range(sum(avec))), grp))
    if not webs:
        continue
    tens = np.stack([web_tensor(avec, m).reshape(-1) for m in webs], axis=1)
    tuples[avec] = dict(webs=webs, tens=tens, pinv=np.linalg.pinv(tens), nw=len(webs))
nlab = sum(t['nw']*math.prod(mult[a] for a in avec) for avec, t in tuples.items())
cat = math.comb(N, N//2)//(N//2+1)
print(f'# webs: {len(tuples)} spin tuples, {sum(t["nw"] for t in tuples.values())} webs, labels {nlab}, Catalan {cat}, {time.time()-t00:.1f} s',
      file=sys.stderr, flush=True)
assert nlab == cat

def web_move(avec, r, s, a2, b2):
    """Matrix [nw', nw] of sum_alpha tau_alpha (leg r) tau_alpha (leg s) between the web bases of avec and the new tuple."""
    new = list(avec); new[r] = a2; new[s] = b2; new = tuple(new)
    if new not in tuples:
        return None, new
    src = tuples[avec]; shape = [a+1 for a in avec]
    X = src['tens'].T.reshape([src['nw']]+shape)
    out = 0
    for al in range(3):
        Y = np.tensordot(X, tau[(avec[r], a2)][al], axes=([1+r], [1])); Y = np.moveaxis(Y, -1, 1+r)
        Y = np.tensordot(Y, tau[(avec[s], b2)][al], axes=([1+s], [1])); Y = np.moveaxis(Y, -1, 1+s)
        out = out+Y
    out = out.reshape(src['nw'], -1).T
    Wm = tuples[new]['pinv'] @ out
    err = float(np.max(np.abs(tuples[new]['tens'] @ Wm-out))) if out.size else 0.0
    assert err < 1e-8, err
    Wm[np.abs(Wm) < 1e-10] = 0
    return Wm, new

# ---------------------------------------------------------------- labels with total x-momentum Kx
offset = {}; keep = {}; tot = 0
for avec, t in tuples.items():
    dims = [mult[a] for a in avec]
    ks = np.zeros(dims, np.int64)
    for r, a in enumerate(avec):
        shape = [1]*Ly; shape[r] = dims[r]
        ks = ks+np.array(mk[a]).reshape(shape)
    ok = (ks.reshape(-1) % Lx) == Kx
    comp = np.full(ok.size, -1, np.int64); comp[ok] = np.arange(ok.sum())
    keep[avec] = comp; offset[avec] = tot; tot += int(ok.sum())*t['nw']
dim = tot

rows_, cols_, vals_ = [], [], []
diag = np.zeros(dim)
for avec, t in tuples.items():
    dims = [mult[a] for a in avec]; nw = t['nw']
    E = np.zeros(dims)
    for r, a in enumerate(avec):
        shape = [1]*Ly; shape[r] = dims[r]
        E = E+np.array(mE[a]).reshape(shape)
    comp = keep[avec]; sel = np.nonzero(comp >= 0)[0]
    diag[offset[avec]+(comp[sel][:, None]*nw+np.arange(nw)[None, :]).reshape(-1)] = np.repeat(E.reshape(-1)[sel], nw)
    strides = [math.prod(dims[r+1:]) for r in range(Ly)]
    for r in range(Ly):
        s = (r+1) % Ly
        if Ly == 2 and r == 1:
            continue
        others = [q for q in range(Ly) if q not in (r, s)]
        for a2 in spins:
            for b2 in spins:
                g = pair_amplitudes(avec[r], avec[s], a2, b2)
                if g is None:
                    continue
                Wm, new = web_move(avec, r, s, a2, b2)
                if Wm is None or not np.any(Wm):
                    continue
                ndims = [mult[a] for a in new]; nstr = [math.prod(ndims[q+1:]) for q in range(Ly)]; nw2 = tuples[new]['nw']
                rest_src = np.zeros(1, np.int64); rest_tgt = np.zeros(1, np.int64)
                for q in others:
                    rest_src = (rest_src[:, None]+np.arange(dims[q])[None, :]*strides[q]).reshape(-1)
                    rest_tgt = (rest_tgt[:, None]+np.arange(dims[q])[None, :]*nstr[q]).reshape(-1)
                gp, gq, gi, gj = np.nonzero(g); gv = g[gp, gq, gi, gj]
                wo, wi = np.nonzero(Wm); wv = Wm[wo, wi]
                src_i = rest_src[:, None]+(gi*strides[r]+gj*strides[s])[None, :]
                tgt_i = rest_tgt[:, None]+(gp*nstr[r]+gq*nstr[s])[None, :]
                cs = comp[src_i]; ct = keep[new][tgt_i]
                okm = (cs >= 0) & (ct >= 0)
                assert np.array_equal(cs >= 0, ct >= 0)
                gvv = np.broadcast_to(gv[None, :], cs.shape)[okm]; cs = cs[okm]; ct = ct[okm]
                rows_.append((offset[new]+ct[:, None]*nw2+wo[None, :]).reshape(-1))
                cols_.append((offset[avec]+cs[:, None]*nw+wi[None, :]).reshape(-1))
                vals_.append((gvv[:, None]*wv[None, :]).reshape(-1))
C = sp.coo_matrix((np.concatenate(vals_), (np.concatenate(rows_), np.concatenate(cols_))), shape=(dim, dim)).tocsr()
C.sum_duplicates(); C.data[np.abs(C.data) < 1e-10] = 0; C.eliminate_zeros()
C = (C+sp.diags(diag)).tocsr()
nz = np.diff(C.tocsc().indptr)
t_build = time.time()-t00
ev = sla.eigs(C, k=min(4, dim-2), which='SR', tol=1e-12, ncv=min(dim-1, 60))[0] if dim > 400 else np.linalg.eigvals(C.toarray())
ev = np.sort_complex(ev)
out = dict(Lx=Lx, Ly=Ly, N=N, lattice='triangular' if tri else 'square', Kx=Kx, row_multiplets={a/2: m for a, m in mult.items()},
           singlet_dim=cat, sector_dim=dim, nnz_per_column_mean=float(nz.mean()), nnz_per_column_max=int(nz.max()),
           lowest=[float(e.real) for e in ev[:4]], max_imag=float(np.max(np.abs(ev.imag))), seconds_build=t_build, seconds=time.time()-t00)

# ---------------------------------------------------------------- y-translation and mirrors as phased permutations of labels; one sector
if '--sector' in sys.argv and Kx in (0, Lx//2 if Lx % 2 == 0 else -1):
    ts = time.time()
    Px = np.zeros((D, D))
    for s_ in range(D):
        t = 0
        for i in range(Lx):
            if bit(s_, i):
                t |= 1 << ((-i) % Lx)
        Px[t, s_] = 1
    Pm = U.conj().T @ Px @ U
    ibar = {}; iphase = {}
    for a in spins:
        for i in range(mult[a]):
            col = Pm[:, pos[(a, i)]]; j = int(np.argmax(np.abs(col)))
            assert abs(abs(col[j])-1) < 1e-8, 'row reflection is not a phased permutation of the multiplets'
            tgt = [i2 for i2 in range(mult[a]) if pos[(a, i2)] == j]; assert len(tgt) == 1
            ibar[(a, i)] = tgt[0]; iphase[(a, i)] = col[j]

    def web_perm(avec, new, axes):
        """Signed permutation of webs when the legs are permuted: new leg q carries old leg axes[q]."""
        src = tuples[avec]; X = src['tens'].T.reshape([src['nw']]+[a+1 for a in avec])
        Y = np.transpose(X, [0]+[1+q for q in axes]).reshape(src['nw'], -1).T
        Pw = tuples[new]['pinv'] @ Y; Pw[np.abs(Pw) < 1e-9] = 0
        tgt = np.argmax(np.abs(Pw), axis=0); sg = Pw[tgt, np.arange(src['nw'])]
        assert np.all((Pw != 0).sum(axis=0) == 1) and np.allclose(np.abs(sg), 1, atol=1e-8), 'legs permutation is not monomial on webs'
        return tgt, sg

    def leg_map(axes):
        perm = np.zeros(dim, np.int64); ph = np.zeros(dim, complex)
        for avec, t in tuples.items():
            dims = [mult[a] for a in avec]; nw = t['nw']; comp = keep[avec]; sel = np.nonzero(comp >= 0)[0]
            if len(sel) == 0:
                continue
            new = tuple(avec[q] for q in axes); ndims = [mult[a] for a in new]
            I = np.array(np.unravel_index(sel, dims)).reshape(Ly, -1)
            f2 = np.ravel_multi_index(tuple(I[q] for q in axes), ndims)
            tgt, sg = web_perm(avec, new, axes)
            src_l = offset[avec]+comp[sel][:, None]*nw+np.arange(nw)[None, :]
            tgt_l = offset[new]+keep[new][f2][:, None]*tuples[new]['nw']+tgt[None, :]
            perm[src_l.reshape(-1)] = tgt_l.reshape(-1); ph[src_l.reshape(-1)] = np.broadcast_to(sg[None, :], src_l.shape).reshape(-1)
        return perm, ph

    def row_reflection():
        perm = np.zeros(dim, np.int64); ph = np.zeros(dim, complex)
        for avec, t in tuples.items():
            dims = [mult[a] for a in avec]; nw = t['nw']; comp = keep[avec]; sel = np.nonzero(comp >= 0)[0]
            if len(sel) == 0:
                continue
            I = np.array(np.unravel_index(sel, dims)).reshape(Ly, -1); J = np.zeros_like(I); f = np.ones(len(sel), complex)
            for r, a in enumerate(avec):
                J[r] = np.array([ibar[(a, i)] for i in range(mult[a])])[I[r]]
                f = f*np.array([iphase[(a, i)] for i in range(mult[a])])[I[r]]
            f2 = np.ravel_multi_index(tuple(J), dims)
            src_l = offset[avec]+comp[sel][:, None]*nw+np.arange(nw)[None, :]
            tgt_l = offset[avec]+comp[f2][:, None]*nw+np.arange(nw)[None, :]
            perm[src_l.reshape(-1)] = tgt_l.reshape(-1); ph[src_l.reshape(-1)] = np.repeat(f, nw)
        return perm, ph

    gens = dict(Ty=leg_map([(q-1) % Ly for q in range(Ly)]), My=leg_map([(-q) % Ly for q in range(Ly)]), Mx=row_reflection())
    comm = {}
    gens['MyMx'] = (gens['My'][0][gens['Mx'][0]], gens['My'][1][gens['Mx'][0]]*gens['Mx'][1])
    for name, (pm, ph) in gens.items():                           # each generator commutes with C:  C[pm[l'], pm[l]] ph[l'] conj... check by action on a random vector
        v = rng.standard_normal(dim)+1j*rng.standard_normal(dim)
        gv = np.zeros(dim, complex); gv[pm] = ph*v
        gCv = np.zeros(dim, complex); Cv = C @ v; gCv[pm] = ph*Cv
        comm[name] = float(np.linalg.norm(C @ gv-gCv)/np.linalg.norm(gCv))
    ky = int(os.environ.get('KY', 0)); py_ = int(os.environ.get('PY', 1)); px_ = int(os.environ.get('PX', 1))
    # all group elements T^n My^p Mx^q with the character chi = exp(2 pi i ky n / Ly) py^p px^q
    def compose(g2, g1):                                          # apply g1 first
        return g2[0][g1[0]], g2[1][g1[0]]*g1[1]
    ident = (np.arange(dim), np.ones(dim, complex)); elems = []
    assert comm['Ty'] < 1e-9
    both = comm['My'] < 1e-9 and comm['Mx'] < 1e-9                # the two mirrors are symmetries (square); otherwise only their product (triangular)
    assert both or comm['MyMx'] < 1e-9
    Tn = ident
    for n in range(Ly):
        for p_ in range(2):
            for q_ in range(2):
                if not both and p_ != q_:
                    continue
                g = Tn
                if p_:
                    g = compose(g, gens['My'])
                if q_:
                    g = compose(g, gens['Mx'])
                elems.append((g, np.exp(2j*math.pi*ky*n/Ly)*(py_ if p_ else 1)*(px_ if q_ else 1)))
        Tn = compose(gens['Ty'], Tn)
    rep = np.arange(dim)
    for (pm, ph), chi in elems:
        np.minimum(rep, pm, out=rep)
    # symmetrised vectors  |l~> = sum_g conj(chi(g)) g |l>  for representatives l
    rr_, cc_, vv_ = [], [], []
    reps = np.nonzero(rep == np.arange(dim))[0]
    for (pm, ph), chi in elems:
        rr_.append(pm[reps]); cc_.append(np.arange(len(reps))); vv_.append(np.conj(chi)*ph[reps])
    E_ = sp.coo_matrix((np.concatenate(vv_), (np.concatenate(rr_), np.concatenate(cc_))), shape=(dim, len(reps))).tocsr()
    sdiag = np.asarray(E_[reps, np.arange(len(reps))]).reshape(-1)
    good = np.abs(sdiag) > 1e-9
    E_ = E_[:, good]; reps = reps[good]; sdiag = sdiag[good]
    Cg = (sp.diags(1/sdiag) @ C[reps, :] @ E_).tocsr(); Cg.data[np.abs(Cg.data) < 1e-10] = 0; Cg.eliminate_zeros()
    # Gram matrix of labels: webs of the same row labels overlap, everything else is orthonormal
    gb = []
    for avec, t in tuples.items():
        nk = int((keep[avec] >= 0).sum())
        if nk:
            gb.append(sp.kron(sp.identity(nk), sp.csr_matrix(t['tens'].T @ t['tens'])))
    Gm = sp.block_diag(gb).tocsr(); Gg = (E_.conj().T @ Gm @ E_).tocsr()
    Kg = Gg @ Cg
    herm = float(abs(Kg-Kg.conj().T).max()/abs(Kg).max())
    nzg = np.diff(Cg.tocsc().indptr)
    evg = sla.eigs(Cg, k=min(4, len(reps)-2), which='SR', tol=1e-12, ncv=min(len(reps)-1, 60))[0] if len(reps) > 400 else np.linalg.eigvals(Cg.toarray())
    evg = np.sort_complex(evg)
    out.update(sector=dict(ky=ky, py=py_, px=px_, group=len(elems), dim=int(len(reps)), nnz_per_column_mean=float(nzg.mean()),
                           nnz_per_column_max=int(nzg.max()), lowest=[float(e.real) for e in evg[:4]], commutators=comm,
                           hermiticity_defect_GC=herm, gram_nnz_per_row=float(Gg.nnz/len(reps)), seconds=time.time()-ts))
print(json.dumps(out), flush=True)
