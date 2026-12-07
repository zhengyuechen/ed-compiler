#!/usr/bin/env python3
"""Merged layers for the infinite-cylinder line: the excitation tensor B of edc.umps.excitations sits on ONE layer of
the engine (kagome YC8: a ring of 8 spins or the 4 spins between two rings), and the plane-wave ansatz sums over the
layers of the cell.  On a lattice whose layers are pairs of the original layers, the same code puts B on a pair: the
ansatz then holds every perturbation of a 12-spin block, not only sums of single-layer ones.  That is the excitation-
region test.  (edc.umps.vumps.replicate only refolds momenta: B stays on one layer there.)

    latB = block_lattice(lat)                 layers (0, 1), (2, 3), ... of lat merged (an odd last layer stays alone);
                                              bonds kept, two-layer bonds become bonds between merged neighbours
    uB = block_uniform(u, cellB)              the SAME uniform state on the merged lattice: A_L of a merged layer = the
                                              product of the two A_L, re-expressed in the merged layer's basis; C on the
                                              bonds between pairs (the bond inside a pair is contracted, not truncated)

Layer bases.  Every layer kind of the engine has a real basis labelled by (m, k), invariant under reflection x complex
conjugation (edc.dmrg.layer.SiteKind.Ur).  The product of two such bases is invariant under the merged layer's reflection x
conjugation, so its overlap with the merged basis is real and orthogonal; it is computed once per merged kind, per pair
of blocks.  Bit a of the merged layer's product code is spin a of the first layer for a < n0, spin a - n0 of the
second otherwise (block_lattice keeps that order), i.e. merged vector = kron(second, first).

Layers of more than 10 spins need explore/kagome_gap/torus/big_layers.enable(ed, 12) before the merged Model is built.
Tests: test_ublock.py (YC4: energy and gauge of the merged state, merged levels below the single-layer ones, numpy
reference on the merged lattice)."""
import numpy as np
import scipy.sparse as sp


def block_lattice(ed, lat, name=None, start=0):
    """Lattice with layers (2j + start, 2j + start + 1) of lat merged (start = 1: layer 0 stays alone); spins of the
    first layer of a pair first."""
    nl = len(lat.layers); new = []; where = {}
    groups = ([[0]] if start else []) + [[j] + ([j+1] if j+1 < nl else []) for j in range(start, nl, 2)]
    for part in groups:
        ys = []
        for l in part:
            for a in range(len(lat.layers[l])):
                where[(l, a)] = (len(new), len(ys) + a)
            ys += list(lat.layers[l])
        new.append(ys)
    bonds = []
    for l, bl in enumerate(lat.intra):
        bonds += [(*where[(l, a)], *where[(l, b)], J) for a, b, J in bl]
    for l, bl in enumerate(lat.inter):
        bonds += [(*where[(l, a)], *where[(l+1, b)], J) for a, b, J in bl]
    for l, bl in enumerate(lat.far):
        bonds += [(*where[(l, a)], *where[(l+2, b)], J) for a, b, J in bl]
    return ed.Lattice(lat.c, new, bonds, lat.y0, name or (lat.name + f', layers merged in pairs from layer {start}'))


def overlaps(k0, k1, kB, mod):
    """W[(qB, q0, q1)] = real matrix (n_qB x n_q1 n_q0): merged basis^dagger (second (x) first); labels q = (m - n/2, k mod)."""
    lab = lambda kd: {(m - kd.n//2, k % mod): idx for (m, k), idx in kd.blocks.items()}
    b0, b1, bB = lab(k0), lab(k1), lab(kB); W = {}
    for q0, i0 in b0.items():
        for q1, i1 in b1.items():
            qB = (q0[0]+q1[0], (q0[1]+q1[1]) % mod)
            A1, A0 = k1.Ur[:, i1], k0.Ur[:, i0]                      # sparse Ur (edc.dmrg.sparse_layers) or dense
            if sp.issparse(A1) or sp.issparse(A0):
                P = sp.kron(sp.csr_matrix(A1), sp.csr_matrix(A0)).tocsc()
            else:
                P = np.kron(A1, A0)                                    # columns s1 * n_q0 + s0
            M = bB[qB]; Wc = kB.Ur[:, M].conj().T @ P
            Wc = Wc.toarray() if sp.issparse(Wc) else np.asarray(Wc)
            assert np.abs(Wc.imag).max() < 1e-10, 'overlap of the merged basis with the product basis is not real'
            W[(qB, q0, q1)] = np.ascontiguousarray(Wc.real)
    for qB, M in bB.items():                                          # the product basis spans every merged block exactly
        cols = sum(W[k].shape[1] for k in W if k[0] == qB)
        assert cols == len(M), 'merged block and product blocks differ in size'
    return W


def _cp():
    """cupy when a device is there (block_uniform's GPU path), else None."""
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount(); return cp
    except Exception:
        return None


def overlaps_gpu(k0, k1, kB, mod):
    """overlaps() on the device: per pair of blocks the product basis kron(A1, A0) is formed on the card and multiplied
    by the merged basis^dagger (cupyx sparse for sparse merged bases, dense otherwise).  Same values as overlaps(); kept
    on the device (dict of cupy arrays) for _merge_gpu.  YC12 merged pairs (18 spins): ~35 min on the host before."""
    cp = _cp(); import cupyx.scipy.sparse as csp
    lab = lambda kd: {(m - kd.n//2, k % mod): idx for (m, k), idx in kd.blocks.items()}
    b0, b1, bB = lab(k0), lab(k1), lab(kB); W = {}; UH = {}
    A0d = {q: cp.asarray(np.asarray(k0.Ur[:, i].toarray() if sp.issparse(k0.Ur) else k0.Ur[:, i])) for q, i in b0.items()}
    for q1, i1 in b1.items():
        A1 = cp.asarray(np.asarray(k1.Ur[:, i1].toarray() if sp.issparse(k1.Ur) else k1.Ur[:, i1]))
        for q0, A0 in A0d.items():
            qB = (q0[0]+q1[0], (q0[1]+q1[1]) % mod)
            if qB not in UH:
                M = bB[qB]
                if sp.issparse(kB.Ur):
                    UH[qB] = csp.csr_matrix(sp.csr_matrix(kB.Ur[:, M].conj().T).astype(np.complex128))
                else:
                    UH[qB] = cp.asarray(np.ascontiguousarray(kB.Ur[:, M].conj().T))
            P = cp.kron(A1, A0).astype(cp.complex128, copy=False)           # columns s1 * n_q0 + s0
            Wc = UH[qB] @ P; del P
            assert float(cp.abs(Wc.imag).max()) < 1e-10 if Wc.size else True, 'overlap of the merged basis with the product basis is not real'
            W[(qB, q0, q1)] = cp.ascontiguousarray(Wc.real)
    for qB, M in bB.items():
        cols = sum(W[k].shape[1] for k in W if k[0] == qB)
        assert cols == len(M), 'merged block and product blocks differ in size'
    return W


def _merge_gpu(T0, T1, W, mod, dims_mid):
    """_merge() on the device (W from overlaps_gpu); returns host blocks like _merge."""
    cp = _cp(); out = {}; by_x = {}
    for (x1, q1), B in T1.items():
        by_x.setdefault(x1, []).append((q1, B))
    Bd = {}
    for (i, q0), A in T0.items():
        x = (i[0]+q0[0], (i[1]+q0[1]) % mod)
        if not dims_mid.get(x, 0) or x not in by_x:
            continue
        Ad = cp.asarray(A); Di, n0, Dx = A.shape
        for q1, B in by_x[x]:
            k = (x, q1)
            if k not in Bd:
                Bd[k] = cp.asarray(B)
            Bb = Bd[k]; n1, Dj = Bb.shape[1], Bb.shape[2]
            qB = (q0[0]+q1[0], (q0[1]+q1[1]) % mod); w = W[(qB, q0, q1)]
            P = cp.tensordot(Ad, Bb, axes=([2], [0]))                         # (Di, n0, n1, Dj)
            P = cp.ascontiguousarray(P.transpose(0, 2, 1, 3)).reshape(Di, n1*n0, Dj)
            V = cp.tensordot(w, P, axes=([1], [1])).transpose(1, 0, 2); key = (i, qB)   # (Di, n_qB, Dj)
            out[key] = out[key] + V if key in out else cp.ascontiguousarray(V)
    res = {k: cp.asnumpy(v) for k, v in out.items()}; del out, Bd; cp.get_default_memory_pool().free_all_blocks()
    return res


def _merge(T0, T1, W, mod, dims_mid):
    """{(i, q0)}: (D_i, n0, D_x), {(x, q1)}: (D_x, n1, D_j) -> {(i, qB)}: (D_i, n_qB, D_j)."""
    out = {}
    for (i, q0), A in T0.items():
        x = (i[0]+q0[0], (i[1]+q0[1]) % mod)
        if not dims_mid.get(x, 0):
            continue
        for (x1, q1), B in T1.items():
            if x1 != x:
                continue
            qB = (q0[0]+q1[0], (q0[1]+q1[1]) % mod); w = W[(qB, q0, q1)]
            P = np.einsum('asx,xtb->atsb', A, B, optimize=True).reshape(A.shape[0], B.shape[1]*A.shape[1], B.shape[2])
            V = np.einsum('Sp,apb->aSb', w, P, optimize=True); key = (i, qB)
            out[key] = out[key] + V if key in out else V
    return out


def pairs(L, shift):
    """Layers (a, b) of merged layer j and the bond between them: a = shift + 2j, b = a + 1 (mod L)."""
    return [((shift+2*j) % L, (shift+2*j+1) % L) for j in range(L//2)]


def block_uniform(u, cellB, shift=0, gpu=None):
    """umps.Uniform u on the original cell (2 LB layers) -> umps.Uniform on cellB (LB merged layers), the same state.
    shift = 1: pairs (1, 2), (3, 0), ... (cellB from block_lattice(start=1), its cell starting at the merged layer that
    holds the original layer 1).  gpu: overlaps and merges on the device (default: when cupy finds a device)."""
    import umps                                                         # explore/kagome_inf (on sys.path of the caller)
    LB = cellB.L; L = u.L; assert L == 2*LB, 'the cell must hold whole pairs'; mod = u.mod; pr = pairs(L, shift)
    dims = [dict(u.dims[a]) for a, b in pr]; uB = umps.Uniform(cellB, dims)
    gpu = (_cp() is not None) if gpu is None else bool(gpu); ov, mg = (overlaps_gpu, _merge_gpu) if gpu else (overlaps, _merge)
    for j, (a, b) in enumerate(pr):
        k0, k1, kB = u.cell.kind[a], u.cell.kind[b], cellB.kind[j]; assert kB.n == k0.n + k1.n
        W = ov(k0, k1, kB, mod); mid = u.dims[b]
        uB.AL[j] = mg(u.AL[a], u.AL[b], W, mod, mid); uB.AR[j] = mg(u.AR[a], u.AR[b], W, mod, mid)
        uB.AC[j] = mg(u.AL[a], u.AC[b], W, mod, mid); uB.C[j] = {k: v.copy() for k, v in u.C[a].items()}
        del W
        if gpu:
            _cp().get_default_memory_pool().free_all_blocks()
    uB.e = u.e
    return uB


def gauge_errors(uB):
    """Largest |A_L^T A_L - 1| and |A_L C - A_C| over the merged layers (checks of block_uniform)."""
    mod = uB.mod; iso = 0.0; ac = 0.0
    for j in range(uB.L):
        r = (j+1) % uB.L; G = {}
        for (i, q), A in uB.AL[j].items():
            k = (i[0]+q[0], (i[1]+q[1]) % mod); G[k] = G.get(k, 0) + np.einsum('asb,asc->bc', A, A)
        iso = max(iso, max(float(np.abs(g - np.eye(g.shape[0])).max()) for g in G.values()))
        for key, A in uB.AL[j].items():
            i, q = key; k = (i[0]+q[0], (i[1]+q[1]) % mod)
            if k in uB.C[r] and key in uB.AC[j]:
                ac = max(ac, float(np.abs(np.einsum('asb,bc->asc', A, uB.C[r][k]) - uB.AC[j][key]).max()))
    return iso, ac


# ---------------------------------------------------------------- optimal subspace expansion (as MPSKit's OptimalExpand)
def _unmerge(Y, Wby, n0, n1):
    """Merged-layer blocks {(i, qB): (D_i, n_qB, D_j)} -> product blocks {(i, q0, q1): (D_i, n_q0, n_q1, D_j)}."""
    out = {}
    for (i, qB), T in Y.items():
        for q0, q1, w in Wby.get(qB, ()):
            Z = np.einsum('Sp,aSb->apb', w, T, optimize=True).reshape(T.shape[0], n1[q1], n0[q0], T.shape[2])
            out[(i, q0, q1)] = Z.transpose(0, 2, 1, 3)
    return out


def expansion_directions(u, cellX, gX, shift, mod):
    """For each bond b inside a pair of the pairing `shift` (layers a | b): the two-layer gradient Y = H (A_C(a) A_R(b))
    projected on the left null space of A_L(a) and the right null space of A_R(b), per label x of bond b, as its SVD
    (U blocks of the new A_L(a) columns, singular values, V blocks of the new A_R(b) rows), best first."""
    out = {}
    for j, (a, b) in enumerate(pairs(u.L, shift)):
        k0, k1, kB = u.cell.kind[a], u.cell.kind[b], cellX.kind[j]; W = overlaps(k0, k1, kB, mod); Wby = {}
        for (qB, q0, q1), w in W.items():
            Wby.setdefault(qB, []).append((q0, q1, w))
        n0 = {q: len(idx) for q, idx in u.cell.q[a].items()}; n1 = {q: len(idx) for q, idx in u.cell.q[b].items()}
        Y = gX._blocks(j, gX.product(j).apply(gX.AC[j])); Z = _unmerge(Y, Wby, n0, n1); del Y
        dl, dx, dr = u.dims[a], u.dims[b], u.dims[(b+1) % u.L]; per = {}
        for (i, q0, q1), T in Z.items():
            x = (i[0]+q0[0], (i[1]+q0[1]) % mod); per.setdefault(x, []).append((i, q0, q1, T))
        res = {}
        for x, items in per.items():
            rows = sorted({(i, q0) for i, q0, _, _ in items}); cols = sorted({(q1, (x[0]+q1[0], (x[1]+q1[1]) % mod)) for _, _, q1, _ in items})
            ro = {}; r = 0
            for i, q0 in rows:
                ro[(i, q0)] = r; r += dl[i]*n0[q0]
            co = {}; cc = 0
            for q1, jj in cols:
                co[q1] = cc; cc += n1[q1]*dr[jj]
            M = np.zeros((r, cc))
            for i, q0, q1, T in items:
                M[ro[(i, q0)]:ro[(i, q0)]+dl[i]*n0[q0], co[q1]:co[q1]+T.shape[2]*T.shape[3]] = T.reshape(dl[i]*n0[q0], -1)
            Dx = dx.get(x, 0)
            if Dx:
                AL = np.zeros((r, Dx)); AR = np.zeros((Dx, cc))
                for (i, q0), r0 in ro.items():
                    if (i, q0) in u.AL[a]:
                        AL[r0:r0+dl[i]*n0[q0]] = u.AL[a][(i, q0)].reshape(-1, Dx)
                for q1, c0 in co.items():
                    if (x, q1) in u.AR[b]:
                        blk = u.AR[b][(x, q1)]; AR[:, c0:c0+blk.shape[1]*blk.shape[2]] = blk.reshape(Dx, -1)
                M -= AL @ (AL.T @ M); M -= (M @ AR.T) @ AR
            U, s, Vt = np.linalg.svd(M, full_matrices=False)
            res[x] = dict(U=U, s=s, Vt=Vt, rows=ro, cols=co)
        out[b] = dict(a=a, x=res)
    return out


def expand(u, dirs, add):
    """umps.Uniform with bond b enlarged by add[b][x] states per label x: A_L(a) gets the U columns, A_R(b) the V rows
    (zero weight: C, A_C and the other tensors padded with zeros); the represented state is unchanged."""
    import umps
    mod = u.mod; L = u.L; old = [dict(d) for d in u.dims]; new = [dict(d) for d in u.dims]
    for b, kx in add.items():
        for x, k in kx.items():
            if k > 0:
                new[b][x] = old[b].get(x, 0) + k
    v = umps.Uniform(u.cell, new)
    for l in range(L):
        for name in ('AL', 'AR', 'AC'):
            src = getattr(u, name)[l]; dst = {}
            for key, sh in v.keys(l).items():
                T = np.zeros(sh)
                if key in src:
                    S = src[key]; T[:S.shape[0], :, :S.shape[2]] = S
                dst[key] = T
            getattr(v, name)[l] = dst
        v.C[l] = {}
        for x, D in new[l].items():
            Cm = np.zeros((D, D)); S = u.C[l].get(x)
            if S is not None:
                Cm[:S.shape[0], :S.shape[1]] = S
            v.C[l][x] = Cm
    for b, kx in add.items():
        a = dirs[b]['a']
        for x, k in kx.items():
            if k <= 0:
                continue
            d = dirs[b]['x'][x]; D0 = old[b].get(x, 0); assert k <= d['U'].shape[1], 'more new states than directions'
            for (i, q0), r0 in d['rows'].items():
                nq = len(u.cell.q[a][q0]); Di = old[a].get(i, 0)
                if Di:
                    v.AL[a][(i, q0)][:Di, :, D0:D0+k] = d['U'][r0:r0+Di*nq, :k].reshape(Di, nq, k)
            for q1, c0 in d['cols'].items():
                jj = (x[0]+q1[0], (x[1]+q1[1]) % mod); nq = len(u.cell.q[b][q1]); Dj = old[b+1 if b+1 < L else 0].get(jj, 0)
                if Dj:
                    v.AR[b][(x, q1)][D0:D0+k, :, :Dj] = d['Vt'][:k, c0:c0+nq*Dj].reshape(k, nq, Dj)
    v.e = u.e
    return v


def choose(dirs, extra, c, floor=1e-12):
    """New states per bond and label: the `extra[b]` largest singular values of the projected gradient over all labels of
    bond b (above floor), counts made symmetric under (M, K) -> (-M, -K) as the sector sizes of the line (sym_dims)."""
    add = {}
    for b, d in dirs.items():
        cand = sorted(((float(sv), x) for x, r in d['x'].items() for sv in r['s'] if sv > floor), key=lambda t: -t[0])[:extra.get(b, 0)]
        k = {}
        for _, x in cand:
            k[x] = k.get(x, 0) + 1
        for x in list(k):
            xp = (-x[0], (-x[1]) % c)
            if xp in d['x']:
                k[xp] = max(k.get(xp, 0), k[x])
        add[b] = {x: min(n, d['x'][x]['U'].shape[1]) for x, n in k.items()}
    return add


def optimal_expand(u, merged, extra=None, add=None, c=None):
    """One expansion of every bond of the cell: merged = {shift: (cellX, geoX)} for shift 0 and 1 (all four bonds of a
    four-layer cell lie inside a pair of one of the two pairings); the directions come from the converged state u
    (umps.Uniform with environments not needed: the GPU builds its own).  add = {bond: {label: count}} (e.g. from the
    spectrum rule), or extra = {bond: count} with choose().  Returns (expanded umps.Uniform, directions, add)."""
    import edc.umps.vumps as ug
    import cupy as cp
    dirs = {}
    for shift, (cellX, geoX) in merged.items():
        cp.get_default_memory_pool().free_all_blocks()
        uX = block_uniform(u, cellX, shift); gX = ug.UniformGPU(geoX, uX.dims, batched=False).from_host(uX); gX.environments(tol=1e-12); del uX
        dirs.update(expansion_directions(u, cellX, gX, shift, u.mod)); del gX; cp.get_default_memory_pool().free_all_blocks()
    if add is None:
        add = choose(dirs, extra, c)
    add = {b: {x: min(k, dirs[b]['x'][x]['U'].shape[1]) if x in dirs[b]['x'] else 0 for x, k in kx.items()} for b, kx in add.items()}
    return expand(u, dirs, add), dirs, add
