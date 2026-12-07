#!/usr/bin/env python3
"""Which level did a layer-DMRG triplet converge to?  Full 2D momentum and sublattice pattern of a saved S_z = 1 state on a kagome torus
from its transition amplitudes with the saved ground state.

    torus_ident.py ENGINE_DIR CROSSK_DIR TORUS_DIR measure c L t ground.npz out.json triplet.npz [triplet.npz ...]
    torus_ident.py ENGINE_DIR CROSSK_DIR TORUS_DIR test out.json          12-site torus (2,0),(0,2): host DMRG states against dense ED

Torus as in torus_layers.kagome_torus(c, L, t): cells (x, y), x mod c, rows y = 0 .. L-1, (x, y + L) = (x - t, y); sublattices 0, 1 in the
ring of row y (cylinder layer 2y), sublattice 2 in its single layer (2y + 1).  A momentum q = (q1, q2) in units of 2 pi per a1, a2 is allowed
if c q1 and t q1 + L q2 are integers.  For the ground state |0> (Gamma, S = 0) and a triplet |t> (S_z = 1, momentum K along a1):

    v_s(q) = < t | sum over the spins of sublattice s of exp(2 pi i (q1 x + q2 y)) S+ | 0 >

vanishes unless q is the momentum of |t> (for exact eigenstates).  It is computed per layer with the overlap environments of
explore/kagome_gap/cross_k.py (State, Pair, layer_op; imported, not changed) and summed over the rows with the phase exp(2 pi i q2 y), so
one pass gives every allowed q2 at q1 = K / c.  Output per triplet: W(q2) = sum_s |v_s(q)|^2, its share of the total, and v_s at every q.
A DMRG state that is close to one momentum eigenstate puts its weight on one q2; a mixture spreads it.  The sublattice vector v_s at the
peak tells the little-group pattern; two triplets at symmetry-related momenta with the same pattern belong to one symmetry-degenerate level.
"""
import sys, os, json, math, time
from fractions import Fraction as Fr
import numpy as np

ENG, CK, TOR = sys.argv[1], sys.argv[2], sys.argv[3]
for p in (ENG, CK, TOR):
    sys.path.insert(0, p)
import edc.dmrg.layer as ed
import big_layers
big_layers.enable(ed, 12)
from torus_layers import kagome_torus
import cross_k as ck


def coords(lat, c, L, t):
    """(x, y, sublattice) of every spin, per chain layer, from the positions kagome_torus gives (fold order)."""
    n = 2*L; rank = [v for k in range(L) for v in (k, n - 1 - k)]; out = []
    for r, ys in enumerate(lat.layers):
        lay = rank[r]; y = lay // 2; row = []
        for p in ys:
            if lay % 2 == 0:
                u = (Fr(p) - Fr(y, 2)) % c
                row.append((int(u) % c, y, 0) if u.denominator == 1 else (int(u - Fr(1, 2)) % c, y, 1))
            else:
                u = (Fr(p) - Fr(y, 2) - Fr(1, 4)) % c; assert u.denominator == 1; row.append((int(u) % c, y, 2))
        out.append(row)
    return out


def allowed_q2(q1, c, L, t):
    return sorted({Fr(m, 1) / L - Fr(t) * q1 / L for m in range(L)}, key=lambda v: v % 1)


def layer_amplitudes(pair, model, cd, K, c):
    """{(layer r, sublattice s): <A| sum_{spins of s in r} exp(2 pi i q1 x) S+ |B>} with q1 chosen so that the operator carries K."""
    out = {}; sign = None
    for r in range(model.n):
        kd = model.kinds[model.site_kind[r]]
        for s in sorted({a[2] for a in cd[r]}):
            for sg in ((sign,) if sign is not None else (1, -1)):
                O = None
                for a, (x, y, sb) in enumerate(cd[r]):
                    if sb == s:
                        term = np.exp(2j*np.pi*sg*K*x/c)*kd.op('+', a); O = term if O is None else O + term
                try:
                    op = ck.layer_op(kd, O.tocsr(), (1, K % c), model.mod)
                except AssertionError:
                    continue
                sign = sg; break
            assert sign is not None, 'no phase convention satisfies the selection rule'
            v = pair.close(pair.step(pair.OL[r], (0, 0), r, op), r + 1); out[(r, s)] = complex(v)
    return out, Fr(sign * K, c) % 1


def layer_operator(kd, cdr, s, K, c, sign):
    O = None
    for a, (x, y, sb) in enumerate(cdr):
        if sb == s:
            term = np.exp(2j*np.pi*sign*K*x/c)*kd.op('+', a); O = term if O is None else O + term
    return O.tocsr()


def ground_gram(pair0, model, cd, K, c, sign):
    """C[(l, s), (l', s')] = <0| O_{l,s}^dagger O_{l',s'} |0> for the operators of layer_amplitudes (same q1, same phase convention): the
    Gram matrix of the vectors O_{l,s}|0>, which span the single-spin-flip space of sector K when |0> carries K = 0 exactly."""
    n = model.n; mod = model.mod; subs = [sorted({a[2] for a in cd[r]}) for r in range(n)]
    ops = {(r, s): layer_operator(model.kinds[model.site_kind[r]], cd[r], s, K, c, sign) for r in range(n) for s in subs[r]}
    C = {}
    for l in range(n):
        kd = model.kinds[model.site_kind[l]]
        for s in subs[l]:
            Od = ops[(l, s)].conj().T.tocsr()
            for s2 in subs[l]:
                M = (Od @ ops[(l, s2)]).tocsr()
                C[((l, s), (l, s2))] = complex(pair0.close(pair0.step(pair0.OL[l], (0, 0), l, ck.layer_op(kd, M, (0, 0), mod)), l + 1))
            sh = (-1, (-K) % mod); E = pair0.step(pair0.OL[l], (0, 0), l, ck.layer_op(kd, Od, (-1, (-K) % c), mod))
            for l2 in range(l + 1, n):
                kd2 = model.kinds[model.site_kind[l2]]
                for s2 in subs[l2]:
                    v = complex(pair0.close(pair0.step(E, sh, l2, ck.layer_op(kd2, ops[(l2, s2)], (1, K % c), mod)), l2 + 1))
                    C[((l, s), (l2, s2))] = v; C[((l2, s2), (l, s))] = np.conj(v)
                E = pair0.step(E, sh, l2, None)
    return C


def visible(amp, C, cd, q1, c, L, t, rel=1e-8):
    """Squared norm of the projection of the (normalised) triplet onto span{O_{l,s}|0>}: a C^+ a^* with a = amplitudes <t|O_{l,s}|0>;
    plus the same per q2 with the 3 x 3 Gram matrices of the row-Fourier vectors (exact split if |0> is a pure Gamma state)."""
    keys = sorted(amp); a = np.array([amp[k] for k in keys]); G = np.array([[C[(k1, k2)] for k2 in keys] for k1 in keys])
    w, U = np.linalg.eigh(G); keep = w > rel*w.max(); Gi = (U[:, keep]/w[keep]) @ U[:, keep].conj().T
    tot = float(np.real(a @ Gi @ a.conj())); per = {}
    for q2 in allowed_q2(q1, c, L, t):
        ph = {k: np.exp(2j*np.pi*float(q2)*cd[k[0]][0][1]) for k in keys}
        v = np.zeros(3, complex); g = np.zeros((3, 3), complex)
        for k in keys:
            v[k[1]] += ph[k]*amp[k]
        for k1 in keys:
            for k2 in keys:
                g[k1[1], k2[1]] += np.conj(ph[k1])*ph[k2]*C[(k1, k2)]
        wq, Uq = np.linalg.eigh(g); kq = wq > rel*max(w.max(), 1e-300); gi = (Uq[:, kq]/wq[kq]) @ Uq[:, kq].conj().T
        per[str(q2 % 1)] = dict(P=float(np.real(v @ gi @ v.conj())), gram_eigenvalues=[float(x) for x in wq])
    return dict(P=tot, gram_eigenvalues=[float(x) for x in w], dropped=int((~keep).sum()), per_q2=per)


def subspace_check(amp, C, cd, q1, c, L, t, rel=1e-8):
    """How far the probe subspaces of different q2 overlap, and how well the ground state keeps the translation along a2.
    Basis change to the row-Fourier vectors b_{q2,s} = sum_y exp(2 pi i q2 y) b_{y,s}; Gram G_F = F^dagger C F.
      - off-diagonal blocks of G_F vanish if |0> is invariant under T_a2; 'offdiag_rel' = ||G_F[q,q']|| / sqrt(||G_F[q,q]|| ||G_F[q',q']||);
      - principal-angle cosines between span{b_{q,s}} and span{b_{q',s}} (singular values of the whitened off-diagonal block);
      - row spread: for each sublattice, the diagonal <0|O_{y,s}^dagger O_{y,s}|0> over the rows y (equal for a T_a2-invariant |0>);
      - P_total (full Gram) against P_blockdiag (sum of the per-q2 projections, which assumes the blocks are orthogonal)."""
    keys = sorted(amp); qs = allowed_q2(q1, c, L, t); fk = [(q, s) for q in qs for s in range(3) if any(k[1] == s for k in keys)]
    F = np.zeros((len(keys), len(fk)), complex)
    for i, k in enumerate(keys):
        y = cd[k[0]][0][1]
        for j, (q, s) in enumerate(fk):
            if s == k[1]:
                F[i, j] = np.exp(2j*np.pi*float(q)*y)
    Cm = np.array([[C[(k1, k2)] for k2 in keys] for k1 in keys]); a = np.array([amp[k] for k in keys])
    GF = F.conj().T @ Cm @ F; vF = a @ F                                    # vF[(q,s)] = <t| b_{q,s} > (amplitudes are <t|O|0>)
    def pinv_h(M):
        w, U = np.linalg.eigh(M); keep = w > rel*max(w.max(), 1e-300); return (U[:, keep]/w[keep]) @ U[:, keep].conj().T, w
    Gi, w = pinv_h(GF); P_total = float(np.real(vF @ Gi @ vF.conj()))
    blocks = {str(q % 1): [j for j, (qq, s) in enumerate(fk) if qq == q] for q in qs}
    per = {}; white = {}
    for q, idx in blocks.items():
        B = GF[np.ix_(idx, idx)]; Bi, wb = pinv_h(B); per[q] = float(np.real(vF[idx] @ Bi @ vF[idx].conj()))
        keep = wb > rel*max(wb.max(), 1e-300); wv, V = np.linalg.eigh(B); white[q] = V[:, wv > rel*max(wv.max(), 1e-300)] / np.sqrt(wv[wv > rel*max(wv.max(), 1e-300)])
    off = {}
    for qa, ia in blocks.items():
        for qb, ib in blocks.items():
            if qa < qb:
                Bab = GF[np.ix_(ia, ib)]
                rel_norm = float(np.linalg.norm(Bab) / np.sqrt(np.linalg.norm(GF[np.ix_(ia, ia)]) * np.linalg.norm(GF[np.ix_(ib, ib)])))
                cos = np.linalg.svd(white[qa].conj().T @ Bab @ white[qb], compute_uv=False)
                off[f'{qa}|{qb}'] = dict(offdiag_rel=rel_norm, principal_cosines=[float(x) for x in cos])
    rows = {}
    for s in range(3):
        vals = [float(np.real(C[(k, k)])) for k in keys if k[1] == s]
        if vals:
            rows[s] = dict(values=vals, spread_rel=(max(vals) - min(vals)) / np.mean(vals))
    W = {q: float(np.sum(np.abs(vF[idx])**2)) for q, idx in blocks.items()}; Wt = sum(W.values())
    return dict(P_total=P_total, P_blockdiag=float(sum(per.values())), P_per_q2=per, W_share={q: (W[q]/Wt if Wt else 0.0) for q in W},
                offdiag=off, row_diagonal=rows, gram_eigen_min=float(w.min()), gram_eigen_max=float(w.max()))


def half_shift_maps(model, cd, c, L, t, mod):
    """Translation by (L/2) a2 (rows y -> y + L/2; across row L: x -> x - t).  In fold order it takes chain layer p to layer n-1-p (checked
    here), so <psi|T|psi> is the overlap of the state with its own reversal.  Per layer: {source block label: (target label, matrix)}."""
    import scipy.sparse as sps
    assert L % 2 == 0, 'needs an even number of rows'
    n = model.n; where = {v: (r, a) for r in range(n) for a, v in enumerate(cd[r])}; maps = []
    for r in range(n):
        phi = []; tgt = None
        for a, (x, y, s) in enumerate(cd[r]):
            y2, x2 = y + L//2, x
            if y2 >= L:
                y2 -= L; x2 = (x - t) % c
            r2, a2 = where[(x2, y2, s)]; tgt = r2 if tgt is None else tgt; assert r2 == tgt; phi.append(a2)
        assert tgt == n - 1 - r, 'the half translation is not the chain reversal for this torus'
        ks, kt = model.kinds[model.site_kind[r]], model.kinds[model.site_kind[tgt]]; d = 1 << ks.n
        codes = np.arange(d, dtype=np.int64); new = np.zeros(d, dtype=np.int64)
        for a in range(ks.n):
            new |= ((codes >> a) & 1) << phi[a]
        P = sps.csr_matrix((np.ones(d), (new, codes)), shape=(d, d)); out = {}
        for (m, k), idx in ks.blocks.items():
            W = P @ ks.Ur[:, idx]; nW = np.linalg.norm(W); hit = None
            for (m2, k2), idx2 in kt.blocks.items():
                if m2 != m:
                    continue
                Bm = kt.Ur[:, idx2].conj().T @ W
                if abs(np.linalg.norm(Bm) - nW) < 1e-9*max(1.0, nW):
                    hit = ((m2, k2 % mod), Bm); break
            assert hit is not None, 'the half translation leaves the labelled layer blocks'
            out[(m, k % mod)] = hit
        maps.append(out)
    return maps


def half_shift_expectation(S, model, maps):
    """<psi| T_{(L/2) a2} |psi> for a saved state S (cross_k.State): ket position p paired with bra position n-1-p."""
    n = model.n; mod = model.mod; add = lambda a, b: (a[0] + b[0], (a[1] + b[1]) % mod)
    blocks = [S.blocks(r) for r in range(n)]; X = {((0, 0), S.label): np.ones((1, 1))}
    for p in range(n):
        A = blocks[p]; B = blocks[n - 1 - p]; F = maps[p]
        Aby = {}
        for (i, q), arr in A.items():
            Aby.setdefault(i, []).append((q, arr))
        Bby = {(add(jl, q2), q2): (jl, arr) for (jl, q2), arr in B.items()}
        new = {}
        for (i, j), Xij in X.items():
            for q, Aarr in Aby.get(i, []):
                if q not in F:
                    continue
                q2, Fm = F[q]; hit = Bby.get((j, q2))
                if hit is None:
                    continue
                jl, Barr = hit
                Y = np.tensordot(Xij, Aarr, axes=([0], [0]))                    # (D_bra(j), n_q, D_ket(i+q))
                Z = np.tensordot(Fm, Y, axes=([1], [1]))                         # (n_q2, D_bra(j), D_ket(i+q))
                val = np.tensordot(Z, Barr.conj(), axes=([0, 1], [1, 2]))        # (D_ket(i+q), D_bra(jl))
                key = (add(i, q), jl); new[key] = new[key] + val if key in new else val
        X = new
    assert list(X) == [(S.label, (0, 0))], list(X)
    return complex(X[(S.label, (0, 0))][0, 0])


def half_shift_classes(K, c, L, t):
    """Allowed q2 at q1 = K/c and the eigenvalue exp(-2 pi i q . (0, L/2)) of T_{(L/2) a2} for each (the sign convention of the phase does not
    matter when all eigenvalues are real, which holds for the tori used here)."""
    q1 = Fr(K, c) % 1; out = {}
    for q2 in allowed_q2(q1, c, L, t):
        lam = np.exp(-2j*np.pi*float(q2)*(L//2)); out[str(q2 % 1)] = [round(lam.real, 12), round(lam.imag, 12)]
    return out


def halfshift(c, L, t, out, files):
    lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t); maps = half_shift_maps(model, cd, c, L, t, model.mod)
    res = dict(lattice=lat.name, translation=f'(0, {L//2}) rows', states=[])
    for f in files:
        S = ck.State(ed, model, f); val = half_shift_expectation(S, model, maps); nrm = float(np.real(ck.Pair(S, S).value)); K = S.label[1]
        cls = half_shift_classes(K, c, L, t); lam = sorted({tuple(v) for v in cls.values()})
        rec = dict(file=os.path.basename(f), label=S.label, norm=nrm, T=[val.real, val.imag], classes=cls)
        if len(lam) == 2 and all(abs(l[1]) < 1e-9 for l in lam):
            rec['weight_plus'] = (1 + val.real/nrm)/2; rec['weight_minus'] = (1 - val.real/nrm)/2
        res['states'].append(rec)
        print(f'{os.path.basename(f)}: label {S.label}, norm {nrm:.10f}, <T> = {val.real:+.8f}{val.imag:+.2e}i; classes {cls}'
              + (f'; weight on T = +1: {rec["weight_plus"]:.6f}, on T = -1: {rec["weight_minus"]:.6f}' if 'weight_plus' in rec else ''), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


def test_half(c, L, t, Ds, out):
    """Check of the half translation on a torus with more rows (24 sites: kagome_torus(2, 4)): host DMRG ground state (S_z = 0, K = 0) and
    lowest S_z = 1 states of every K, raised step by step; near convergence a non-degenerate eigenstate must give <T> = +1 or -1."""
    lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t); maps = half_shift_maps(model, cd, c, L, t, model.mod)
    res = dict(lattice=lat.name, rows=[])
    for nup, K in [(lat.N//2, 0)] + [(lat.N//2 + 1, K) for K in range(c)]:
        eng = ed.DMRG(model, nup, K, seed=0); prev = None
        for D in Ds:
            for al in (1e-3, 1e-4, 0.0, 0.0, 0.0):
                E = eng.sweep(D, al, 1e-10)
            S = ck.State(ed, model, eng); T = half_shift_expectation(S, model, maps)
            res['rows'].append(dict(nup=nup, K=K, D=D, E=E, T=[T.real, T.imag], dE=None if prev is None else E - prev)); prev = E
            print(f'{lat.name}: nup {nup}, K {K}, D {D}: E = {E:.10f}, <T_(L/2)a2> = {T.real:+.8f}{T.imag:+.1e}i', flush=True)
    json.dump(res, open(out, 'w'), indent=1)


class Reversed:
    """T|psi> for T = T_{(L/2) a2} written as a state in the same chain order (duck-typed for cross_k.Pair: model, n, label, blocks(r)).
    Position r of T|psi> holds the image of position s = n-1-r of |psi>: bonds swapped, physical index mapped by F_s."""
    def __init__(self, S, model, maps):
        self.S, self.model, self.n, self.maps = S, model, model.n, maps; mod = model.mod; n = self.n
        self.shift = []                                                    # momentum offset q' - q of each source layer (checked constant)
        for s in range(n):
            d = {((q2[1] - q[1]) % mod) for q, (q2, _) in maps[s].items()}; assert len(d) == 1 and all(q2[0] == q[0] for q, (q2, _) in maps[s].items()), d
            self.shift.append(d.pop())
        self.add = lambda a, b: (a[0] + b[0], (a[1] + b[1]) % mod)
        tot = S.label; extra = sum(self.shift) % mod; self.label = (tot[0], (tot[1] + extra) % mod); self.tot = tot; self._c = {}

    def blocks(self, r):
        if r in self._c:
            return self._c[r]
        n = self.n; s = n - 1 - r; mod = self.model.mod; A = self.S.blocks(s); F = self.maps[s]
        after = sum(self.shift[s + 1:]) % mod                               # momentum offsets of the source layers right of s
        out = {}
        for (jl, q), arr in A.items():
            jr = self.add(jl, q); left = (self.tot[0] - jr[0], (self.tot[1] - jr[1] + after) % mod); q2, Fm = F[q]
            out[(left, q2)] = np.einsum('ps,asb->bpa', Fm, arr)              # (D_jr, n_q2, D_jl)
        if len(self._c) > 4:
            self._c.clear()
        self._c[r] = out; return out


def layer_maps(model, perms, targets):
    """Per chain layer r: the spin relabelling perms[r] (index a of layer r -> index in layer targets[r]) as blocks of the labelled layer bases."""
    import scipy.sparse as sps
    out = []
    for r in range(model.n):
        ks, kt = model.kinds[model.site_kind[r]], model.kinds[model.site_kind[targets[r]]]; d = 1 << ks.n
        codes = np.arange(d, dtype=np.int64); new = np.zeros(d, dtype=np.int64)
        for a in range(ks.n):
            new |= ((codes >> a) & 1) << perms[r][a]
        P = sps.csr_matrix((np.ones(d), (new, codes)), shape=(d, d)); m_ = {}
        for (m, k), idx in ks.blocks.items():
            W = P @ ks.Ur[:, idx]; nW = np.linalg.norm(W); hit = None
            for (m2, k2), idx2 in kt.blocks.items():
                if m2 == m:
                    Bm = kt.Ur[:, idx2].conj().T @ W
                    if abs(np.linalg.norm(Bm) - nW) < 1e-9*max(1.0, nW):
                        hit = ((m2, k2 % model.mod), Bm); break
            assert hit is not None, 'the map leaves the labelled layer blocks'
            m_[(m, k % model.mod)] = hit
        out.append(m_)
    return out


class Mapped:
    """g|psi> for a symmetry g that maps every chain layer onto itself (position map identity), e.g. the reflection y -> y0 - y of the
    engine (lat.P).  The layer momentum label may go k -> s_r + k or k -> s_r - k; cumulative labels follow.  Duck-typed for cross_k.Pair."""
    def __init__(self, S, model, maps):
        self.S, self.model, self.n, self.maps = S, model, model.n, maps; mod = model.mod; self.kind = []; self.s = []
        for r in range(self.n):
            plus = {((q2[1] - q[1]) % mod) for q, (q2, _) in maps[r].items()}; minus = {((q2[1] + q[1]) % mod) for q, (q2, _) in maps[r].items()}
            if len(plus) == 1:
                self.kind.append(+1); self.s.append(plus.pop())
            else:
                assert len(minus) == 1, 'layer map is neither a shift nor a reflection of the momentum label'; self.kind.append(-1); self.s.append(minus.pop())
        assert len(set(self.kind)) == 1, 'all layers must map momenta the same way'
        self.sg = self.kind[0]; tot = S.label
        self.label = (tot[0], (sum(self.s) + self.sg*tot[1]) % mod); self._c = {}

    def blocks(self, r):
        if r in self._c:
            return self._c[r]
        mod = self.model.mod; A = self.S.blocks(r); F = self.maps[r]; before = sum(self.s[:r]); out = {}
        for (jl, q), arr in A.items():
            left = (jl[0], (before + self.sg*jl[1]) % mod); q2, Fm = F[q]
            out[(left, q2)] = np.einsum('ps,asb->apb', Fm, arr)
        if len(self._c) > 4:
            self._c.clear()
        self._c[r] = out; return out


def reflection_maps(model):
    lat = model.lat; return layer_maps(model, [lat.P[r] for r in range(model.n)], list(range(model.n)))


def symmetry_classes(S, model, tmaps, pmaps, with_energy=True):
    """Weights (and energies) of |psi> in the four classes of two commuting involutions T (half translation) and P (reflection), valid where
    both square to 1 and commute on the sector: Pi_ab = (1 + a T)(1 + b P)/4."""
    R = Reversed(S, model, tmaps); Pm = Mapped(S, model, pmaps); PR = Mapped(R, model, pmaps)
    for X in (R, Pm, PR):
        assert X.label == S.label, (X.label, S.label)
    pairs = {'1': ck.Pair(S, S), 'T': ck.Pair(S, R), 'P': ck.Pair(S, Pm), 'PT': ck.Pair(S, PR)}
    nrm = float(np.real(pairs['1'].value)); ex = {k: complex(p.value)/nrm for k, p in pairs.items()}
    H = {k: hamiltonian_pair(p, model)/nrm for k, p in pairs.items()} if with_energy else None
    out = dict(expect={k: [v.real, v.imag] for k, v in ex.items()}, classes={})
    for a in (1, -1):
        for b in (1, -1):
            w = (ex['1'] + a*ex['T'] + b*ex['P'] + a*b*ex['PT']).real/4
            rec = dict(weight=w)
            if with_energy and w > 1e-10:
                rec['E'] = (H['1'] + a*H['T'] + b*H['P'] + a*b*H['PT']).real/4/w
            out['classes'][f'T{"+" if a > 0 else "-"}P{"+" if b > 0 else "-"}'] = rec
    if with_energy:
        out['H'] = {k: [v.real, v.imag] for k, v in H.items()}
    return out


def _orbits(bonds, Ta, Tb):
    seen = set(); out = []
    for a, b, J in bonds:
        if (a, b) in seen:
            continue
        orb = []; x, y = a, b
        while (x, y) not in seen:
            seen.add((x, y)); orb.append((x, y)); x, y = Ta[x], Tb[y]
        out.append((orb, J))
    return out


def _momentum_op(kd, comp, sites, ph, dm, c, mod):
    """sum_t ph^t S^comp_{sites[t]} as layer blocks; the momentum label shift is found from the selection rule."""
    O = None
    for t, a in enumerate(sites):
        term = (ph**t) * kd.op(comp, a); O = term if O is None else O + term
    O = O.tocsr()
    for k in range(c):
        try:
            return ck.layer_op(kd, O, (dm, k), mod)
        except AssertionError:
            continue
    raise AssertionError('no momentum label fits the operator')


def hamiltonian_pair(pair, model):
    """<A| H |B> for the Heisenberg model of model.lat (intra-layer bonds, neighbouring layers, two layers apart), bond class by bond class:
    sum over an orbit of c bonds (a_t, b_t) of S_a.S_b = (1/c) sum_q X_q Y_{-q} with X_q = sum_t e^{2 pi i q t/c} S_{a_t}, as cross_k.measure."""
    lat = model.lat; c = lat.c; mod = model.mod; n = model.n; tot = 0.0
    comps = (('z', 'z', 1.0, 0), ('+', '-', 0.5, 1), ('-', '+', 0.5, -1))
    for r in range(n):
        kd = model.kinds[model.site_kind[r]]
        if lat.intra[r]:
            O = None
            for a, b, J in lat.intra[r]:
                for cx, cy, cf, dm in comps:
                    term = (J*cf)*(kd.op(cx, a) @ kd.op(cy, b)); O = term if O is None else O + term
            tot += pair.close(pair.step(pair.OL[r], (0, 0), r, ck.layer_op(kd, O.tocsr(), (0, 0), mod)), r + 1)
    for gap, lists in ((1, lat.inter), (2, lat.far)):
        for r, bonds in enumerate(lists):
            if not bonds:
                continue
            r2 = r + gap; kd, k2 = model.kinds[model.site_kind[r]], model.kinds[model.site_kind[r2]]
            for orb, J in _orbits(bonds, lat.T[r], lat.T[r2]):
                l = len(orb)
                for cx, cy, cf, dm in comps:
                    for q in range(l):
                        ph = np.exp(2j*np.pi*q/l)
                        X = _momentum_op(kd, cx, [a for a, b in orb], ph, dm, c, mod); Y = _momentum_op(k2, cy, [b for a, b in orb], 1/ph, -dm, c, mod)
                        E1 = pair.step(pair.OL[r], (0, 0), r, X); sh = X[0]
                        for rm in range(r + 1, r2):
                            E1 = pair.step(E1, sh, rm, None)
                        E2 = pair.step(E1, sh, r2, Y)
                        tot += (J*cf/l) * pair.close(E2, r2 + 1)
    return complex(tot)


def raise_pair(pair, model):
    """<A| S^-_tot S^+_tot |B>, S^pm_tot = sum over chain layers of the layer sums (one operator per layer; layers commute).  For a state with
    S_z = m:  S(S+1) = m(m+1) + <S^- S^+>.  Same layer: (sum S^-)(sum S^+) as one layer operator; layers r < r2: S^-_r S^+_r2 + S^+_r S^-_r2."""
    n, mod, c = model.n, model.mod, model.lat.c; tot = 0.0
    kinds = [model.kinds[model.site_kind[r]] for r in range(n)]
    up = [_momentum_op(kd, '+', list(range(kd.n)), 1.0, 1, c, mod) for kd in kinds]
    dn = [_momentum_op(kd, '-', list(range(kd.n)), 1.0, -1, c, mod) for kd in kinds]
    for r, kd in enumerate(kinds):
        sp = kd.op('+', 0); sm = kd.op('-', 0)
        for a in range(1, kd.n):
            sp = sp + kd.op('+', a); sm = sm + kd.op('-', a)
        tot += pair.close(pair.step(pair.OL[r], (0, 0), r, ck.layer_op(kd, (sm @ sp).tocsr(), (0, 0), mod)), r + 1)
    for r in range(n):
        for X, Y in ((dn[r], up), (up[r], dn)):
            E1 = pair.step(pair.OL[r], (0, 0), r, X); sh = X[0]
            for r2 in range(r + 1, n):
                tot += pair.close(pair.step(E1, sh, r2, Y[r2]), r2 + 1)
                if r2 < n - 1:
                    E1 = pair.step(E1, sh, r2, None)
    return complex(tot)


def spin_halves(S, model, maps, m):
    """S(S+1) of |psi> and of its two half-translation classes: with [S^2, T] = 0 and T^2 = 1,
    S(S+1)_pm = m(m+1) + (<S^-S^+> +- <S^-S^+ T>)/(1 +- <T>)  (m = S_z of the state)."""
    R = Reversed(S, model, maps); assert R.label == S.label
    p0 = ck.Pair(S, S); nrm = float(np.real(p0.value)); a = raise_pair(p0, model)/nrm; del p0
    pT = ck.Pair(S, R); T = complex(pT.value)/nrm; b = raise_pair(pT, model)/nrm; del pT
    base = m*(m + 1); out = dict(norm=nrm, T=[T.real, T.imag], SmSp=[a.real, a.imag], SmSpT=[b.real, b.imag], SS_total=base + a.real)
    for sg, nm in ((1, 'plus'), (-1, 'minus')):
        w = (1 + sg*T.real)/2
        out[f'w_{nm}'] = w; out[f'SS_{nm}'] = base + (a.real + sg*b.real)/(1 + sg*T.real) if w > 1e-12 else float('nan')
    return out


def test_spin(out):
    """12-site torus: <S^- S^+> and <S^- S^+ T> from raise_pair against the full product-basis vectors (bit = 1 is spin up)."""
    c, L, t = 2, 2, 0; lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t)
    maps = half_shift_maps(model, cd, c, L, t, model.mod); N = lat.N; res = []
    def raise_full(v):
        w = np.zeros_like(v)
        for b in np.nonzero(np.abs(v) > 0)[0]:
            for g in range(N):
                if not (b >> g) & 1:
                    w[b | (1 << g)] += v[b]
        return w
    for K in range(c):
        eng = ed.DMRG(model, N//2 + 1, K, seed=0)
        for D in (4, 8, 64):
            for al in (1e-3, 1e-4, 0.0, 0.0, 0.0):
                E = eng.sweep(D, al, 1e-10)
            S = ck.State(ed, model, eng); R = Reversed(S, model, maps)
            v, vr = full_vector(S, model), full_vector(R, model)
            pops = {bin(i).count('1') for i in np.nonzero(np.abs(v) > 1e-14)[0]}; assert pops == {N//2 + 1}, pops
            ex_a = np.vdot(raise_full(v), raise_full(v)).real/np.vdot(v, v).real; ex_b = np.vdot(raise_full(v), raise_full(vr))/np.vdot(v, v).real
            sh = spin_halves(S, model, maps, 1)
            da, db = abs(sh['SmSp'][0] - ex_a), abs(complex(*sh['SmSpT']) - ex_b)
            res.append(dict(K=K, D=D, E=E, exact_SmSp=ex_a, SmSp=sh['SmSp'][0], exact_SmSpT=[ex_b.real, ex_b.imag], SmSpT=sh['SmSpT'], halves=sh))
            print(f"12 sites, S_z = 1, K {K}, D {D}: E {E:.10f}; <S-S+> {sh['SmSp'][0]:.12f} (full vector {ex_a:.12f}, diff {da:.1e}); <S-S+T> {sh['SmSpT'][0]:+.12f} "
                  f"(full {ex_b.real:+.12f}, diff {db:.1e}); S(S+1) total {sh['SS_total']:.10f}, halves {sh['SS_plus']:.10f} / {sh['SS_minus']:.10f}", flush=True)
            assert da < 1e-10 and db < 1e-10
    json.dump(res, open(out, 'w'), indent=1); print('test_spin: all checks passed')


def projected_energies(S, model, maps):
    """E = <H>, <T>, <H T>; with T^2 = 1 and [H, T] = 0: w_pm = (1 +- <T>)/2, E_pm = (E +- <H T>)/(1 +- <T>), E = w_+ E_+ + w_- E_-."""
    R = Reversed(S, model, maps); assert R.label == S.label, (R.label, S.label); pT = ck.Pair(S, R); p0 = ck.Pair(S, S)
    E = hamiltonian_pair(p0, model).real; HT = hamiltonian_pair(pT, model); T = complex(pT.value); nrm = float(np.real(p0.value))
    E, HT, T = E/nrm, HT/nrm, T/nrm
    wp, wm = (1 + T.real)/2, (1 - T.real)/2
    Ep = (E + HT.real)/(1 + T.real) if wp > 1e-12 else float('nan'); Em = (E - HT.real)/(1 - T.real) if wm > 1e-12 else float('nan')
    return dict(E=E, T=[T.real, T.imag], HT=[HT.real, HT.imag], w_plus=wp, w_minus=wm, E_plus=Ep, E_minus=Em, reconstructed=wp*Ep + wm*Em, norm=nrm)


def full_vector(S, model):
    """Full product-basis vector of a saved state (small tori only).  Index = sum_r x_r 2^(N - offset[r+1]), bit a of x_r = spin a of layer r."""
    psi = {(0, 0): np.ones((1, 1))}
    for r in range(model.n):
        kd = model.kinds[model.site_kind[r]]; new = {}
        for (i, q), A in S.blocks(r).items():
            if i not in psi:
                continue
            idx = kd.blocks[(q[0], q[1] % kd.c)] if (q[0], q[1] % kd.c) in kd.blocks else kd.blocks[q]
            U = kd.Ur[:, idx]; v = np.einsum('ap,asb,xs->bpx', psi[i], A, U).reshape(A.shape[2], -1)
            j = (i[0] + q[0], (i[1] + q[1]) % model.mod); new[j] = new[j] + v if j in new else v
        psi = new
    (lab, v), = psi.items(); return v.ravel()


def resolve(amp, cd, q1, c, L, t):
    rows = {}
    for q2 in allowed_q2(q1, c, L, t):
        v = np.zeros(3, complex)
        for (r, s), a in amp.items():
            y = cd[r][0][1]; v[s] += np.exp(2j*np.pi*float(q2)*y) * a
        rows[str(q2 % 1)] = v
    tot = sum(float(np.sum(np.abs(v)**2)) for v in rows.values())
    return {q2: dict(W=float(np.sum(np.abs(v)**2)), share=float(np.sum(np.abs(v)**2))/tot if tot else 0.0,
                     v=[[float(z.real), float(z.imag)] for z in v]) for q2, v in rows.items()}, tot


def measure(c, L, t, ground, triplets, out):
    lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t); t0 = time.perf_counter()
    B = ck.State(ed, model, ground); assert B.label[0] == lat.N//2, 'ground state must have S_z = 0'
    pair0 = ck.Pair(B, B); grams = {}
    res = dict(lattice=lat.name, ground=os.path.basename(ground), ground_label=B.label, ground_norm=float(np.real(pair0.value)), triplets=[])
    for f in triplets:
        A = ck.State(ed, model, f); pair = ck.Pair(A, B); assert pair.shift[0] == 1, 'triplet must have one more up spin'
        nA = float(np.real(ck.Pair(A, A).value))
        K = pair.shift[1]; amp, q1 = layer_amplitudes(pair, model, cd, K, c); rows, tot = resolve(amp, cd, q1, c, L, t)
        sign = 1 if Fr(K, c) % 1 == q1 else -1
        if K not in grams:
            grams[K] = ground_gram(pair0, model, cd, K, c, sign)
        vis = visible(amp, grams[K], cd, q1, c, L, t); chk = subspace_check(amp, grams[K], cd, q1, c, L, t)
        res['triplets'].append(dict(file=os.path.basename(f), K=K, q1=str(q1), norm=nA, total=tot, by_q2=rows, visible=vis, subspaces=chk,
                                    amplitudes=[[k[0], k[1], v.real, v.imag] for k, v in sorted(amp.items())], seconds=time.perf_counter() - t0))
        print(f'   P_total {chk["P_total"]:.6f}, P_blockdiag {chk["P_blockdiag"]:.6f}; largest off-diagonal block (relative) '
              f'{max([o["offdiag_rel"] for o in chk["offdiag"].values()] or [0]):.3e}; largest principal cosine '
              f'{max([max(o["principal_cosines"] or [0]) for o in chk["offdiag"].values()] or [0]):.3e}; row spread '
              + ', '.join(f's{s}: {r_["spread_rel"]:.2e}' for s, r_ in chk['row_diagonal'].items()), flush=True)
        print(f'{os.path.basename(f)}: K = {K}, q1 = {q1}; norm {nA:.10f}; total weight {tot:.6f}; ' + '; '.join(f'q2 = {q2}: share {r_["share"]:.4f}' for q2, r_ in rows.items())
              + f'; visible fraction {vis["P"]:.6f} (per q2: ' + ', '.join(f'{q}: {v["P"]:.6f}' for q, v in vis['per_q2'].items()) + f'; dropped {vis["dropped"]})', flush=True)
    res['grams'] = {str(K): [[k1[0], k1[1], k2[0], k2[1], v.real, v.imag] for (k1, k2), v in sorted(G.items())] for K, G in grams.items()}
    json.dump(res, open(out, 'w'), indent=1)


def eigspaces(V, P):
    """Orthonormal bases of the eigenspaces of the unitary P restricted to span(V) (V orthonormal columns)."""
    a = V.conj().T @ P @ V; lam = np.linalg.eigvals(a); out = []; seen = []
    for l in lam:
        if any(abs(l - s) < 1e-6 for s in seen):
            continue
        seen.append(l); u, sv, wh = np.linalg.svd(a - l*np.eye(len(a))); null = wh[sv < 1e-8].conj().T
        if null.shape[1]:
            out.append(V @ null)
    assert sum(o.shape[1] for o in out) == V.shape[1], 'eigenspaces do not span the level'
    return out


def joint(V, A, B):
    """Joint eigenvectors of two commuting unitaries A, B inside span(V)."""
    vecs = []
    for W in eigspaces(V, A):
        for X in eigspaces(W, B):
            vecs += [X[:, k] for k in range(X.shape[1])]
    return vecs


def test(out):
    """12-site torus: host DMRG (exact at this size) against dense ED with translations built from coords()."""
    c, L, t = 2, 2, 0; lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t)
    gl = [(r, a) for r in range(model.n) for a in range(len(cd[r]))]; gi = {g: i for i, g in enumerate(gl)}; N = len(gl)
    xyz = [cd[r][a] for r, a in gl]; where = {v: i for i, v in enumerate(xyz)}
    bonds = [(gi[(l, a)], gi[(l, b)], J) for l, bl in enumerate(lat.intra) for a, b, J in bl] + \
            [(gi[(l, a)], gi[(l + 1, b)], J) for l, bl in enumerate(lat.inter) for a, b, J in bl] + \
            [(gi[(l, a)], gi[(l + 2, b)], J) for l, bl in enumerate(lat.far) for a, b, J in bl]
    assert len(bonds) == 2*N, len(bonds)
    T1 = [where[((x + 1) % c, y, s)] for x, y, s in xyz]
    T2 = [where[(x % c, y + 1, s)] if y + 1 < L else where[((x - t) % c, 0, s)] for x, y, s in xyz]
    def sector(nup):
        st = [b for b in range(1 << N) if bin(b).count('1') == nup]; idx = {b: i for i, b in enumerate(st)}; H = np.zeros((len(st), len(st)))
        for i, b in enumerate(st):
            for u, v, J in bonds:
                bu, bv = (b >> u) & 1, (b >> v) & 1; H[i, i] += J*(0.25 if bu == bv else -0.25)
                if bu != bv:
                    H[idx[b ^ (1 << u) ^ (1 << v)], i] += 0.5*J
        def perm(P):
            M = np.zeros((len(st), len(st)))
            for i, b in enumerate(st):
                nb = 0
                for g in range(N):
                    if (b >> g) & 1:
                        nb |= 1 << P[g]
                M[idx[nb], i] = 1
            return M
        return st, idx, H, perm(T1), perm(T2)
    s0, i0, H0, A0, B0 = sector(N//2); s1, i1, H1, A1, B1 = sector(N//2 + 1)
    for H, A_, B_ in ((H0, A0, B0), (H1, A1, B1)):
        assert np.abs(H @ A_ - A_ @ H).max() < 1e-12 and np.abs(H @ B_ - B_ @ H).max() < 1e-12, 'translations do not commute with H'
    e0, U0 = np.linalg.eigh(H0); g = U0[:, 0]; assert e0[1] - e0[0] > 1e-6
    assert abs(g @ A0 @ g - 1) < 1e-9 and abs(g @ B0 @ g - 1) < 1e-9, 'ground state is not at Gamma'
    # exact S_z = 1 levels resolved by momentum: joint eigenbasis of H, T1, T2 inside each degenerate level
    e1, U1 = np.linalg.eigh(H1); levels = []; i = 0
    while i < 12:
        j = i
        while j < len(e1) and e1[j] - e1[i] < 1e-8:
            j += 1
        for vec in joint(U1[:, i:j].astype(complex), A1, B1):
            k1 = np.angle(vec.conj() @ A1 @ vec)/(2*np.pi) % 1; k2 = np.angle(vec.conj() @ B1 @ vec)/(2*np.pi) % 1
            assert abs(abs(vec.conj() @ A1 @ vec) - 1) < 1e-8 and abs(abs(vec.conj() @ B1 @ vec) - 1) < 1e-8, 'not a joint momentum eigenvector'
            levels.append((e1[i], round(k1, 6) % 1, round(k2, 6) % 1, vec))
        i = j
    def splus(q1, q2, s):
        M = np.zeros((len(s1), len(s0)), complex)
        for ii, b in enumerate(s0):
            for gg, (x, y, sb) in enumerate(xyz):
                if sb == s and not (b >> gg) & 1:
                    M[i1[b | (1 << gg)], ii] += np.exp(2j*np.pi*(q1*x + q2*y))
        return M
    Bsf = np.zeros((len(s1), N), complex)                              # the single-spin-flip vectors S_i^+ |g>
    for ii, b in enumerate(s0):
        for gg in range(N):
            if not (b >> gg) & 1:
                Bsf[i1[b | (1 << gg)], gg] += g[ii]
    us, ss, _ = np.linalg.svd(Bsf, full_matrices=False); Qsf = us[:, ss > 1e-10*ss.max()]
    p_exact = lambda vec: float(np.sum(np.abs(Qsf.conj().T @ vec)**2))
    res = dict(lattice=lat.name, ground_E=float(e0[0]), single_flip_rank=int(Qsf.shape[1]), sectors=[])
    eng0 = None
    for nup, K in ((N//2, 0),):
        eng0 = ed.DMRG(model, nup, K, seed=0)
        for D in (64, 128, 256, 256, 256, 256):
            E0d = eng0.sweep(D, 1e-3 if D < 256 else 0.0, 1e-10)
    assert abs(E0d - e0[0]) < 1e-8, (E0d, e0[0])
    B = ck.State(ed, model, eng0)
    maps = half_shift_maps(model, cd, c, L, t, model.mod); Tg = half_shift_expectation(B, model, maps)
    print(f'ground: <T_(L/2)a2> = {Tg.real:+.12f}{Tg.imag:+.1e}i (exact Gamma: +1)', flush=True); assert abs(Tg - 1) < 1e-8
    res['ground_T'] = [Tg.real, Tg.imag]
    for K in range(c):
        eng = ed.DMRG(model, N//2 + 1, K, seed=1)
        for D in (64, 128, 256, 256, 256, 256):
            E = eng.sweep(D, 1e-3 if D < 256 else 0.0, 1e-10)
        A = ck.State(ed, model, eng); pair = ck.Pair(A, B); amp, q1 = layer_amplitudes(pair, model, cd, K, c); rows, tot = resolve(amp, cd, q1, c, L, t)
        sign = 1 if Fr(K, c) % 1 == q1 else -1; vis = visible(amp, ground_gram(ck.Pair(B, B), model, cd, K, c, sign), cd, q1, c, L, t)
        lowK = [lv for lv in levels if abs(lv[1] - float(q1)) < 1e-6]; Emin = min(lv[0] for lv in lowK)
        exact = {}; exactP = {}
        for lv in lowK:
            if lv[0] - Emin < 1e-8:
                v = np.array([lv[3].conj() @ splus(float(q1), lv[2], s) @ g for s in range(3)])
                key = str(Fr(lv[2]).limit_denominator(12) % 1); exact[key] = float(np.sum(np.abs(v)**2)); exactP[key] = p_exact(lv[3])
        Tt = half_shift_expectation(A, model, maps); lowv = [lv for lv in lowK if lv[0] - Emin < 1e-8]
        exactT = [complex(lv[3].conj() @ B1 @ lv[3]) for lv in lowv]
        if len(lowv) == 1:
            assert abs(Tt - exactT[0]) < 1e-8, (Tt, exactT)
        else:                                                              # DMRG picks a combination; with equal single-flip weights the W split fixes it
            Ws = [rows[str(Fr(lv[2]).limit_denominator(12) % 1)]['W'] for lv in lowv]
            pred = sum(w*e for w, e in zip(Ws, exactT))/sum(Ws); assert abs(Tt - pred) < 1e-6, (Tt, pred)
        print(f'   <T_(L/2)a2> of the DMRG triplet {Tt.real:+.12f}{Tt.imag:+.1e}i; exact eigenvalues of the level {[round(e.real, 9) for e in exactT]}', flush=True)
        res['sectors'].append(dict(K=K, q1=str(q1), E_dmrg=E, E_exact=Emin, dmrg_W={q: r_['W'] for q, r_ in rows.items()}, exact_W_per_momentum=exact, total=tot,
                                   dmrg_visible=vis['P'], exact_visible_per_momentum=exactP, dmrg_T=[Tt.real, Tt.imag], exact_T=[[e.real, e.imag] for e in exactT]))
        print(f'K = {K} (q1 = {q1}): DMRG {E:.10f}, exact lowest {Emin:.10f}; DMRG W(q2) {dict((q, round(r_["W"], 8)) for q, r_ in rows.items())}; '
              f'exact |v|^2 of each momentum eigenstate of that level {exact}; visible fraction DMRG {vis["P"]:.10f}, exact {exactP}', flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    mode = sys.argv[4]
    if mode == 'test':
        test(sys.argv[5])
    elif mode == 'testspin':
        test_spin(sys.argv[5])
    elif mode == 'testproj':                                              # 12-site torus: projected energies of low-D DMRG states against ED
        c, L, t = 2, 2, 0; lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t); maps = half_shift_maps(model, cd, c, L, t, model.mod)
        N = lat.N; nb = [N - int(lat.offset[r + 1]) for r in range(model.n)]; bit = {(r, a): nb[r] + a for r in range(model.n) for a in range(len(cd[r]))}
        gb = [(bit[(l, a)], bit[(l, b)], J) for l, bl in enumerate(lat.intra) for a, b, J in bl] + [(bit[(l, a)], bit[(l + 1, b)], J) for l, bl in enumerate(lat.inter) for a, b, J in bl] \
            + [(bit[(l, a)], bit[(l + 2, b)], J) for l, bl in enumerate(lat.far) for a, b, J in bl]
        where = {v: (r, a) for r in range(model.n) for a, v in enumerate(cd[r])}; perm = {}
        for r in range(model.n):
            for a, (x, y, s) in enumerate(cd[r]):
                y2, x2 = y + L//2, x
                if y2 >= L:
                    y2 -= L; x2 = (x - t) % c
                perm[bit[(r, a)]] = bit[where[(x2, y2, s)]]
        d = 1 << N; codes = np.arange(d); H = np.zeros((d, d))
        for u, v, J in gb:
            bu, bv = (codes >> u) & 1, (codes >> v) & 1; H[codes, codes] += J*np.where(bu == bv, 0.25, -0.25)
            fl = codes[bu != bv]; H[fl ^ (1 << u) ^ (1 << v), fl] += 0.5*J
        newc = np.zeros(d, dtype=np.int64)
        for g in range(N):
            newc |= ((codes >> g) & 1) << perm[g]
        Tm = np.zeros((d, d)); Tm[newc, codes] = 1.0; assert np.abs(H @ Tm - Tm @ H).max() < 1e-12 and np.abs(Tm @ Tm - np.eye(d)).max() < 1e-12
        out = []
        for nup, K, D in ((N//2, 0, 4), (N//2, 0, 8), (N//2 + 1, 0, 4), (N//2 + 1, 0, 8), (N//2 + 1, 1, 6)):
            eng = ed.DMRG(model, nup, K, seed=3)
            for al in (1e-2, 1e-3, 0.0, 0.0):
                E = eng.sweep(D, al, 1e-10)
            S = ck.State(ed, model, eng); pe = projected_energies(S, model, maps); v = full_vector(S, model); v = v/np.linalg.norm(v)
            Pp = (np.eye(d) + Tm)/2; Pm = (np.eye(d) - Tm)/2; ev = lambda M: float(np.real(v.conj() @ M @ v))
            ex = dict(E=ev(H), T=ev(Tm), w_plus=ev(Pp), w_minus=ev(Pm))
            ex['E_plus'] = ev(Pp @ H @ Pp)/ex['w_plus'] if ex['w_plus'] > 1e-12 else float('nan')
            ex['E_minus'] = ev(Pm @ H @ Pm)/ex['w_minus'] if ex['w_minus'] > 1e-12 else float('nan')
            ok = all(abs(pe[k] - ex[k]) < 1e-8 for k in ('E', 'w_plus', 'w_minus', 'E_plus', 'E_minus') if not np.isnan(ex[k])) and abs(pe['T'][0] - ex['T']) < 1e-8 and abs(E - ex['E']) < 1e-8
            print(f'nup {nup} K {K} D {D}: DMRG E {E:.10f}; tool E {pe["E"]:.10f} <T> {pe["T"][0]:+.8f} w+ {pe["w_plus"]:.8f} E+ {pe["E_plus"]:.8f} E- {pe["E_minus"]:.8f} '
                  f'reconstructed {pe["reconstructed"]:.10f}; ED: E {ex["E"]:.10f} <T> {ex["T"]:+.8f} E+ {ex["E_plus"]:.8f} E- {ex["E_minus"]:.8f}; agree {ok}', flush=True)
            assert ok; out.append(dict(nup=nup, K=K, D=D, tool=pe, exact=ex))
        json.dump(out, open(sys.argv[5], 'w'), indent=1)
    elif mode in ('testsym', 'sym'):                                       # four classes of (half translation, reflection)
        if mode == 'testsym':
            c, L, t = 2, 2, 0; files = None
        else:
            c, L, t = (int(v) for v in sys.argv[5:8]); files = sys.argv[9:]
        lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t)
        tmaps = half_shift_maps(model, cd, c, L, t, model.mod); pmaps = reflection_maps(model); res = []
        if mode == 'testsym':
            N = lat.N; nb = [N - int(lat.offset[r + 1]) for r in range(model.n)]; bit = {(r, a): nb[r] + a for r in range(model.n) for a in range(len(cd[r]))}
            gb = [(bit[(l, a)], bit[(l, b)], J) for l, bl in enumerate(lat.intra) for a, b, J in bl] + [(bit[(l, a)], bit[(l + 1, b)], J) for l, bl in enumerate(lat.inter) for a, b, J in bl] \
                + [(bit[(l, a)], bit[(l + 2, b)], J) for l, bl in enumerate(lat.far) for a, b, J in bl]
            where = {v: (r, a) for r in range(model.n) for a, v in enumerate(cd[r])}; pt = {}; pp = {}
            for r in range(model.n):
                for a, (x, y, s) in enumerate(cd[r]):
                    y2, x2 = y + L//2, x
                    if y2 >= L:
                        y2 -= L; x2 = (x - t) % c
                    pt[bit[(r, a)]] = bit[where[(x2, y2, s)]]; pp[bit[(r, a)]] = bit[(r, lat.P[r][a])]
            d = 1 << N; codes = np.arange(d); H = np.zeros((d, d))
            for u, v, J in gb:
                bu, bv = (codes >> u) & 1, (codes >> v) & 1; H[codes, codes] += J*np.where(bu == bv, 0.25, -0.25)
                fl = codes[bu != bv]; H[fl ^ (1 << u) ^ (1 << v), fl] += 0.5*J
            def permm(pm):
                nc = np.zeros(d, dtype=np.int64)
                for g in range(N):
                    nc |= ((codes >> g) & 1) << pm[g]
                M = np.zeros((d, d)); M[nc, codes] = 1.0; return M
            Tm, Pmat = permm(pt), permm(pp)
            assert np.abs(H @ Pmat - Pmat @ H).max() < 1e-12 and np.abs(Pmat @ Pmat - np.eye(d)).max() < 1e-12
            m6 = np.array([bin(x).count('1') == N//2 for x in range(d)]); Hs = H[np.ix_(m6, m6)]; ew, ev = np.linalg.eigh(Hs)
            g0 = np.zeros(d); g0[m6] = ev[:, 0]; print(f'  exact ground E {ew[0]:.10f} (next {ew[1]:.10f}): <P> {g0 @ Pmat @ g0:+.8f}, <T> {g0 @ Tm @ g0:+.8f}', flush=True)
            for D in (32, 64, 256):
                eng = ed.DMRG(model, N//2, 0, seed=5)
                for al in (1e-2, 1e-3, 0.0, 0.0, 0.0, 0.0):
                    Eg = eng.sweep(D, al, 1e-10)
                v = full_vector(ck.State(ed, model, eng), model); v = v/np.linalg.norm(v)
                print(f'  DMRG ground D {D}: E {Eg:.10f}, <P> {float(np.real(v.conj() @ Pmat @ v)):+.8f}, |<exact|psi>|^2 {abs(np.vdot(g0, v))**2:.8f}', flush=True)
            for nup, K, D in ((N//2, 0, 8), (N//2 + 1, 0, 4), (N//2 + 1, 0, 8)):
                eng = ed.DMRG(model, nup, K, seed=5)
                for al in (1e-2, 1e-3, 0.0, 0.0):
                    eng.sweep(D, al, 1e-10)
                S = ck.State(ed, model, eng); sc = symmetry_classes(S, model, tmaps, pmaps); v = full_vector(S, model); v = v/np.linalg.norm(v); I = np.eye(d)
                comm = float(np.linalg.norm(Tm @ Pmat @ v - Pmat @ Tm @ v)); print(f'  nup {nup} K {K} D {D}: ||(TP - PT) psi|| = {comm:.2e}', flush=True)
                ok = True
                for a in (1, -1):
                    for b in (1, -1):
                        Pi = (I + a*Tm + b*Pmat + a*b*(Pmat @ Tm))/4; w = float(np.real(v.conj() @ Pi @ v)); key = f'T{"+" if a > 0 else "-"}P{"+" if b > 0 else "-"}'
                        Ecl = float(np.real(v.conj() @ H @ Pi @ v))/w if w > 1e-10 else float('nan'); tl = sc['classes'][key]
                        ok &= abs(tl['weight'] - w) < 1e-8 and (np.isnan(Ecl) or abs(tl.get('E', np.nan) - Ecl) < 1e-7)
                        print(f'  nup {nup} K {K} D {D} {key}: tool w {tl["weight"]:.8f} E {tl.get("E", float("nan")):.8f} | ED w {w:.8f} E {Ecl:.8f}', flush=True)
                assert ok; res.append(dict(nup=nup, K=K, D=D, tool=sc))
            json.dump(res, open(sys.argv[5], 'w'), indent=1)
        else:
            for f in files:
                S = ck.State(ed, model, f); t0 = time.perf_counter(); sc = symmetry_classes(S, model, tmaps, pmaps); sc.update(file=os.path.basename(f), label=S.label, seconds=time.perf_counter() - t0)
                res.append(sc)
                print(f'{os.path.basename(f)}: label {S.label}; <T> {sc["expect"]["T"][0]:+.6f} <P> {sc["expect"]["P"][0]:+.6f} <PT> {sc["expect"]["PT"][0]:+.6f}; '
                      + '; '.join(f'{k}: w {v["weight"]:.6f} E {v.get("E", float("nan")):.6f}' for k, v in sc['classes'].items()) + f'; {sc["seconds"]:.0f} s', flush=True)
            json.dump(res, open(sys.argv[8], 'w'), indent=1)
    elif mode == 'proj':
        c, L, t = (int(v) for v in sys.argv[5:8]); lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); cd = coords(lat, c, L, t)
        maps = half_shift_maps(model, cd, c, L, t, model.mod); res = dict(lattice=lat.name, states=[])
        for f in sys.argv[9:]:
            S = ck.State(ed, model, f); cls = half_shift_classes(S.label[1], c, L, t)
            assert all(abs(abs(v[0]) - 1) < 1e-9 and abs(v[1]) < 1e-9 for v in cls.values()), 'T^2 is not 1 on this sector: the projectors do not apply'
            t0 = time.perf_counter(); pe = projected_energies(S, model, maps); pe.update(file=os.path.basename(f), label=S.label, classes=cls, seconds=time.perf_counter() - t0)
            res['states'].append(pe)
            print(f'{os.path.basename(f)}: label {S.label}; E {pe["E"]:.8f}; <T> {pe["T"][0]:+.6f}; w+ {pe["w_plus"]:.6f} E+ {pe["E_plus"]:.8f}; w- {pe["w_minus"]:.6f} E- {pe["E_minus"]:.8f}; '
                  f'reconstructed {pe["reconstructed"]:.8f}; {pe["seconds"]:.0f} s', flush=True)
        json.dump(res, open(sys.argv[8], 'w'), indent=1)
    elif mode == 'testhalf':
        c, L, t = (int(v) for v in sys.argv[5:8]); test_half(c, L, t, [int(v) for v in sys.argv[8].split(':')], sys.argv[9])
    elif mode == 'halfshift':
        c, L, t = (int(v) for v in sys.argv[5:8]); halfshift(c, L, t, sys.argv[8], sys.argv[9:])
    else:
        c, L, t = (int(v) for v in sys.argv[5:8]); measure(c, L, t, sys.argv[8], sys.argv[10:], sys.argv[9])
