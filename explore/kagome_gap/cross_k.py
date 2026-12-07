#!/usr/bin/env python3
"""Matrix elements of bond operators between two saved states of the layer DMRG that may sit in DIFFERENT momentum
sectors (kagome gap stage 4
singlet).

    cross_k.py ENGINE_DIR Lx c out.json bra.npz [ket.npz ...] [comp=all|zz] [diag=1] [what=bonds|chi|both|spin|norm] [kop=1]

For one class of bonds related by the translation around the cylinder, (a_t, b_t), t = 0 ... c-1 (t = the cell of one
designated spin of the bond, so that the translation takes bond t to bond t+1),

    D_p(class) = sum_t exp(2 pi i p t / c) S_{a_t} . S_{b_t}          p = 0: the summed bond energy of the class
                                                                       p = c/2: the staggered sum, sign (-1)^t

carries momentum p: it takes a state of momentum K to K + p.  The tool gives <bra| D_p |ket> for p = K_bra - K_ket
for every class of every layer and every pair of neighbouring layers.  Kagome YC cylinder (edc.dmrg.layer.kagome_cylinder):

    ring r, class 'a': bonds (2t, 2t+1) of the ring, t = cell of both spins
            class 'b': bonds (2t+1, 2t+2), t = cell of the first spin
    between a ring and a c-spin layer (either order), class 'lo': the layer spin t with the ring spin at y - 1/4,
            class 'hi': with the ring spin at y + 1/4; t = cell of the layer spin

Meaning of the size.  If the two states are the sum and the difference of a pattern |P> and its translate T|P>, with
bond energies e + (-1)^t d on the class, then |<bra| D_{c/2} |ket>| = c d: the value divided by c is the staggered part
of the bond energy, per bond.

How.  Both states are block tensors with the labels (number of up spins, momentum) of everything to the left on every
bond.  Left of the operator the two states carry the same label on a bond, right of it the bra's label is the ket's
plus (m_bra - m_ket, K_bra - K_ket).  The mixed environments of the two states are contracted once from each end
(tensors as stored: a normalised state in any canonical form gives the same contraction); the operator sits on one
layer (ring classes) or on two (sum over q of X_q on the first layer times Y_{p-q} on the second, as the engine writes
its couplings).  The layer basis of the engine is invariant under (reflection of the cylinder) x (complex conjugation)
and the tensors are real, so a class that the reflection maps to itself gives a real number ('a') and a class it maps to
itself with the opposite staggered sign an imaginary one ('b' at p = c/2); 'lo' and 'hi' are exchanged by it.

comp=zz: only the S^z S^z part, times 3 (exact between two singlets; three times fewer steps).
diag=1: also <state| D_0 |state> of every class for the bra and every ket: the class-resolved bond energies; their sum
over the classes of one row of bonds must reproduce the row energies of the run outputs.

what=chi (or both): the scalar chirality S_i.(S_j x S_k) of the triangles, summed over each class with the same phase
(function chirality below); for one state (diag) it is non-zero only if the state breaks the reflection P.

what=spin: the bra has one more up spin than the kets (a triplet with S_z = 1 against singlets); <bra| O |ket> for the
spin-raising operators of every layer at the momentum of the bra (function spin_response): how strongly a spin flip on
that layer, applied to the singlet, lands on the triplet.  what=norm kop=K: <ket'| O^dagger O |ket> for the same operators
at momentum K between states of one sector (and for every state itself): the total weight of the spin flip.

Checked against the same matrix elements computed from the vectors on the spins: test_cross_k.py."""
import sys, os, json, math, time
import numpy as np


def _setup(engine_dir):
    sys.path.insert(0, engine_dir)
    import edc.dmrg.layer as ed
    return ed, None


class State:
    """Tensors (M layout), bonds and plans of one saved state; nothing of the engine's library is needed."""
    def __init__(self, ed, model, source):
        n = model.n; self.model = model
        if isinstance(source, str):
            f = np.load(source, allow_pickle=False); self.head = json.loads(str(f['head'])); self.name = os.path.basename(source)[:-4]
            lab = [list(zip(f[f'm{r}'].tolist(), f[f'k{r}'].tolist())) for r in range(n+1)]; dims = [f[f'd{r}'] for r in range(n+1)]
            self.M = [np.ascontiguousarray(f[f'M{r}'], dtype=np.float64) for r in range(n)]
            assert self.head['N'] == model.lat.N and self.head['c'] == model.lat.c and self.head['mod'] == model.mod, 'the file is for another cylinder'
        else:                                                          # an engine (tests)
            lab = [list(zip(b.m.tolist(), b.k.tolist())) for b in source.bond]; dims = [b.dims.copy() for b in source.bond]
            self.M = [np.array(m, dtype=np.float64) for m in source.M]; self.head = {}; self.name = 'engine'
        self.bond = []
        for r in range(n+1):
            b = ed.Bond(lab[r], model.mod, model.lat.N); assert list(zip(b.m.tolist(), b.k.tolist())) == lab[r], 'labels of the file are not sorted as the engine sorts them'
            b.dims[:] = dims[r]; self.bond.append(b)
        self.plan = [ed.Plan(model, r, self.bond[r], self.bond[r+1]) for r in range(n)]
        for r in range(n):
            assert self.M[r].size == self.plan[r].size
        self.label = (int(self.bond[n].m[0]), int(self.bond[n].k[0])); self.n = n

    def layout(self, r):
        """Where the blocks of layer r sit in M[r]: (left label, label of the layer states, start and end of the matrix of
        that left label, its rows D_left, its columns, first column of the block, number of layer states, D_right)."""
        p = self.plan[r]; b0 = self.bond[r]; kd = self.model.kinds[self.model.site_kind[r]]; out = []
        for q, idx in kd.blocks.items():
            s0 = int(idx[0]); nq = len(idx); assert np.array_equal(idx, np.arange(s0, s0+nq)), 'layer states of one label are not contiguous'
            for i in range(p.nL):
                Di = int(p.DL[i]); w = int(p.cw[i, s0])
                if not Di or not w:
                    continue
                c0 = int(p.cst[i, s0]); assert np.all(p.cw[i, s0:s0+nq] == w) and int(p.cst[i, s0+nq-1]) == c0+(nq-1)*w
                out.append(((int(b0.m[i]), int(b0.k[i])), (int(q[0]), int(q[1]) % self.model.mod), int(p.Moff[i]), int(p.Moff[i+1]), Di, int(p.C[i]), c0, nq, w))
        return out

    def blocks(self, r):
        """{(left label, label of the layer states): array (D_left, number of layer states, D_right)} of layer r."""
        M = self.M[r]
        return {(li, q): M[o0:o1].reshape(Di, Ci)[:, c0:c0+nq*w].reshape(Di, nq, w) for li, q, o0, o1, Di, Ci, c0, nq, w in self.layout(r)}


class Pair:
    """<A| ... |B> for two states; A's total label = B's + shift."""
    def __init__(self, A, B):
        self.A, self.B = A, B; self.model = md = A.model; self.n = md.n; self.mod = md.mod
        self.shift = (A.label[0]-B.label[0], (A.label[1]-B.label[1]) % self.mod)
        self._cache = {}
        self.OL = [None]*(self.n+1); self.OR = [None]*(self.n+1)
        self.OL[0] = {(0, 0): np.ones((1, 1))}; self.OR[self.n] = {B.label: np.ones((1, 1))}
        for r in range(self.n):
            self.OL[r+1] = self.step(self.OL[r], (0, 0), r, None)
        for r in range(self.n-1, -1, -1):
            self.OR[r] = self.step_right(self.OR[r+1], r)
        self.value = self.close(self.OL[self.n], self.n) if self.shift == (0, 0) else None     # <A|B> for states of one sector

    def add(self, a, b):
        return (a[0]+b[0], (a[1]+b[1]) % self.mod)

    def lay(self, X, r):
        key = (id(X), r)
        if key not in self._cache:
            if len(self._cache) > 6:
                self._cache.clear()
            self._cache[key] = X.blocks(r)
        return self._cache[key]

    def step(self, E, shift, r, op):
        """Environment of bond r+1 from the one of bond r.  E[i] (D_A(i + shift) x D_B(i)), i = label of the ket.
        op = None or (opshift, {q: (q', matrix n_q' x n_q)}): an operator on layer r, applied to the ket."""
        TA = self.lay(self.A, r); TB = self.lay(self.B, r); new = {}; opshift = (0, 0) if op is None else op[0]
        for (i, q), T in TB.items():
            Ei = E.get(i)
            if Ei is None:
                continue
            if op is None:
                q2 = q; Bm = None
            else:
                hit = op[1].get(q)
                if hit is None:
                    continue
                q2, Bm = hit
            Ab = TA.get((self.add(i, shift), q2))
            if Ab is None:
                continue
            Di, nq, Dj = T.shape; X = (Ei @ T.reshape(Di, nq*Dj)).reshape(Ei.shape[0], nq, Dj)        # (D_A(i'), n_q, D_j)
            if Bm is not None:
                X = np.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)                           # (D_A(i'), n_q', D_j)
            j = self.add(i, q); val = Ab.reshape(-1, Ab.shape[2]).T @ X.reshape(-1, Dj)               # (D_A(j'), D_j)
            new[j] = new[j] + val if j in new else val
        return new

    def step_right(self, E, r):
        """Right environment of bond r from the one of bond r+1 (no operator); E[j] (D_A(j + shift) x D_B(j))."""
        TA = self.lay(self.A, r); TB = self.lay(self.B, r); new = {}
        for (i, q), T in TB.items():
            Ej = E.get(self.add(i, q)); Ab = TA.get((self.add(i, self.shift), q))
            if Ej is None or Ab is None:
                continue
            Di, nq, Dj = T.shape; Z = (T.reshape(Di*nq, Dj) @ Ej.T).reshape(Di, -1)                    # (D_i, n_q D_A(j'))
            val = Ab.reshape(Ab.shape[0], -1) @ Z.T
            new[i] = new[i] + val if i in new else val
        return new

    def close(self, E, r):
        R = self.OR[r]; return sum(np.sum(E[j]*R[j]) for j in E if j in R)


def layer_op(kd, O, shift, mod):
    """A product-basis operator of one layer as blocks {q: (q', matrix)} in the layer basis; it must shift the labels by `shift`."""
    out = {}
    for (m, k), idx in kd.blocks.items():
        W = O @ kd.Ur[:, idx]; tgt = kd.blocks.get((m+shift[0], (k+shift[1]) % kd.c))
        if tgt is None:
            assert (not W.size) or np.abs(W).max() < 1e-10, 'operator leaves the labelled space'
            continue
        Bm = kd.Ur[:, tgt].conj().T @ W
        assert abs(np.linalg.norm(Bm)-np.linalg.norm(W)) < 1e-9*max(1.0, np.linalg.norm(W)), 'operator breaks the selection rule'
        if np.abs(Bm).max() > 1e-13:
            out[(m, k % mod)] = ((m+shift[0], (k+shift[1]) % mod), Bm if np.abs(Bm.imag).max() > 1e-13 else Bm.real.copy())
    return shift, out


COMPS = (('z', 'z', 1.0, 0), ('+', '-', 0.5, 1), ('-', '+', 0.5, -1))


def classes_intra(kd):
    """Classes of bonds inside a ring of 2c spins: name -> list of (t, a, b)."""
    if kd.n != 2*kd.c:
        return {}
    c = kd.c
    return {'a': [(t, 2*t, 2*t+1) for t in range(c)], 'b': [(t, 2*t+1, (2*t+2) % (2*c)) for t in range(c)]}


def classes_inter(lat, l):
    """Classes of bonds between layers l and l+1: 'lo' / 'hi' -> list of (t, a, b), a in layer l, b in layer l+1."""
    c = lat.c; ring_left = len(lat.layers[l]) == 2*c; out = {'lo': [], 'hi': []}
    for a, b, J in lat.inter[l]:
        ring, row = (a, b) if ring_left else (b, a); t = int(math.floor(lat.layers[l+1 if ring_left else l][row]))
        dy = (lat.layers[l if ring_left else l+1][ring] - lat.layers[l+1 if ring_left else l][row]) % c
        out['lo' if dy > c/2 else 'hi'].append((t, a, b))
    assert all(sorted(t for t, _, _ in v) == list(range(c)) for v in out.values())
    return out


def measure(pair, p, comp='all', log=print):
    """<A| D_p(class) |B> for every class; p must equal the momentum shift of the pair (and m_A = m_B)."""
    md = pair.model; lat = md.lat; c = lat.c; mod = md.mod; assert pair.shift == (0, p % mod), 'the operator must carry the momentum difference of the two states'
    comps = COMPS if comp == 'all' else COMPS[:1]; fac = 1.0 if comp == 'all' else 3.0; out = []; t0 = time.perf_counter()
    ph = lambda q, t: np.exp(2j*np.pi*q*t/c)
    for r in range(md.n):
        kd = md.kinds[md.site_kind[r]]
        for name, bonds in classes_intra(kd).items():
            O = None
            for t, a, b in bonds:
                for cx, cy, cf, dm in comps:
                    term = (fac*cf*ph(p, t))*(kd.op(cx, a) @ kd.op(cy, b)); O = term if O is None else O + term
            v = pair.close(pair.step(pair.OL[r], (0, 0), r, layer_op(kd, O.tocsr(), (0, p % c), mod)), r+1)
            out.append(dict(kind='ring', layer=r, ring=r//2, cls=name, re=float(np.real(v)), im=float(np.imag(v))))
        if r+1 < md.n:
            kr = md.kinds[md.site_kind[r+1]]
            for name, bonds in classes_inter(lat, r).items():
                v = 0.0
                for cx, cy, cf, dm in comps:
                    for q in range(c):
                        X = None; Y = None
                        for t, a, b in bonds:
                            X = ph(q, t)*kd.op(cx, a) if X is None else X + ph(q, t)*kd.op(cx, a)
                            Y = ph(p-q, t)*kr.op(cy, b) if Y is None else Y + ph(p-q, t)*kr.op(cy, b)
                        E1 = pair.step(pair.OL[r], (0, 0), r, layer_op(kd, X.tocsr(), (dm, q % c), mod))
                        E2 = pair.step(E1, (dm, q % mod), r+1, layer_op(kr, Y.tocsr(), (-dm, (p-q) % c), mod))
                        v = v + (fac*cf/c)*pair.close(E2, r+2)
                out.append(dict(kind='out' if len(lat.layers[r]) == 2*c else 'in', layer=r, ring=(r+1)//2, cls=name, re=float(np.real(v)), im=float(np.imag(v))))
        log(f'  layer {r}: ' + '  '.join(f'{o["kind"]}/{o["cls"]} {o["re"]:+.6f}{o["im"]:+.6f}i' for o in out if o['layer'] == r) + f'   {time.perf_counter()-t0:.0f} s')
    return out


def chirality(pair, p, comp='all', log=print):
    """<A| sum_t exp(2 pi i p t / c) S_i . (S_j x S_k) |B> for the triangles made of two neighbouring ring spins and the
    layer spin bonded to both, at every pair of neighbouring layers (t = cell of the layer spin).  (i, j, k) runs
    counterclockwise when the cylinder is unrolled with its axis to the right and y (around) upward: for a triangle
    whose apex (the layer spin) points right, (ring spin at y + 1/4, ring spin at y - 1/4, layer spin); apex left,
    (y - 1/4, y + 1/4, layer spin).  S_i.(S_j x S_k) = V.S_k with V = S_i x S_j:
    V^z = (i/2)(S_i^+ S_j^- - S_i^- S_j^+),  V^+ = i (S_i^z S_j^+ - S_i^+ S_j^z),  V^- = i (S_i^- S_j^z - S_i^z S_j^-).
    The operator is odd under complex conjugation and under each reflection of the cylinder, even under their product:
    in the engine's real basis the p = 0 sum is a real matrix, and a state with real tensors can carry a non-zero value
    only if it is not an eigenstate of the reflection P."""
    md = pair.model; lat = md.lat; c = lat.c; mod = md.mod; assert pair.shift == (0, p % mod), 'the operator must carry the momentum difference of the two states'
    ph = lambda q, t: np.exp(2j*np.pi*q*t/c); out = []; t0 = time.perf_counter()
    for r in range(md.n-1):
        kd = md.kinds[md.site_kind[r]]; kr = md.kinds[md.site_kind[r+1]]; ring_left = len(lat.layers[r]) == 2*c; cl = classes_inter(lat, r)
        lo = {t: (a, b) for t, a, b in cl['lo']}; hi = {t: (a, b) for t, a, b in cl['hi']}; kg, ks = (kd, kr) if ring_left else (kr, kd); terms = [[], [], []]
        for t in range(c):
            i, j, k = (hi[t][0], lo[t][0], lo[t][1]) if ring_left else (lo[t][1], hi[t][1], lo[t][0])
            terms[0].append((t, 0.5j*(kg.sp[i] @ kg.sm_[j] - kg.sm_[i] @ kg.sp[j]), ks.sz[k]))
            terms[1].append((t, 1j*(kg.sz[i] @ kg.sp[j] - kg.sp[i] @ kg.sz[j]), ks.sm_[k]))
            terms[2].append((t, 1j*(kg.sm_[i] @ kg.sz[j] - kg.sz[i] @ kg.sm_[j]), ks.sp[k]))
        v = 0.0
        for (cf, dm), tm in zip(((3.0 if comp == 'zz' else 1.0, 0), (0.5, 1), (0.5, -1)), terms):
            if comp == 'zz' and dm:
                continue
            dx = dm if ring_left else -dm
            for q in range(c):
                X = None; Y = None
                for t, Vg, Sl in tm:
                    xo, yo = (Vg, Sl) if ring_left else (Sl, Vg)
                    X = ph(q, t)*xo if X is None else X + ph(q, t)*xo; Y = ph(p-q, t)*yo if Y is None else Y + ph(p-q, t)*yo
                E1 = pair.step(pair.OL[r], (0, 0), r, layer_op(kd, X.tocsr(), (dx, q % c), mod))
                E2 = pair.step(E1, (dx, q % mod), r+1, layer_op(kr, Y.tocsr(), (-dx, (p-q) % c), mod))
                v = v + (cf/c)*pair.close(E2, r+2)
        out.append(dict(kind='chi', layer=r, ring=(r//2 if ring_left else (r+1)//2), cls='apex right' if ring_left else 'apex left', re=float(np.real(v)), im=float(np.imag(v))))
        log(f'  layers {r}, {r+1}: chirality, {out[-1]["cls"]}: {out[-1]["re"]:+.6f}{out[-1]["im"]:+.6f}i   {time.perf_counter()-t0:.0f} s')
    return out


def spin_operators(kd, K, comp='+'):
    """The spin operators of one layer at momentum K, as product-basis matrices: {name: O}.  For a sublattice that the
    reflection of the cylinder maps to itself (the c-spin layers) one operator 's' = c^-1/2 sum_t exp(2 pi i K t / c) S_t;
    for the two sublattices of a ring, which the reflection exchanges, their sum 'p' and difference 'm' over sqrt 2 (the
    combinations the engine uses for its couplings: each is real in the layer basis up to one overall phase)."""
    c = kd.c; subs = sorted(set(kd.sub)); one = {}
    for sb in subs:
        O = None
        for a in range(kd.n):
            if kd.sub[a] == sb:
                term = (np.exp(2j*np.pi*K*kd.cell[a]/c)/math.sqrt(c))*kd.op(comp, a); O = term if O is None else O + term
        one[sb] = O.tocsr()
    if len(subs) == 1:
        return {'s': one[subs[0]]}
    assert len(subs) == 2 and kd.psub[subs[0]] == subs[1]
    return {'p': ((one[subs[0]] + one[subs[1]])/math.sqrt(2)).tocsr(), 'm': ((one[subs[0]] - one[subs[1]])/math.sqrt(2)).tocsr()}


def spin_response(pair, log=print):
    """<A| O |B> for every spin-raising operator O of spin_operators on every layer (A has one more up spin than B; the
    momentum of O is the momentum difference): the amplitude with which a spin flip on that layer, applied to B, lands on A."""
    md = pair.model; dm, K = pair.shift; assert dm in (1, -1), 'the two states must differ by one up spin'; out = []
    for r in range(md.n):
        kd = md.kinds[md.site_kind[r]]
        for name, O in spin_operators(kd, K, '+' if dm == 1 else '-').items():
            v = pair.close(pair.step(pair.OL[r], (0, 0), r, layer_op(kd, O, (dm, K % kd.c), md.mod)), r+1)
            out.append(dict(kind='spin', layer=r, cls=name, re=float(np.real(v)), im=float(np.imag(v))))
    log('  spin response per layer, sum over the operators of |<A|O|B>|^2: ' + ' '.join(f'{sum(o["re"]**2+o["im"]**2 for o in out if o["layer"] == r):.2e}' for r in range(md.n)))
    return out


def spin_norms(pair, K, dm=1, log=print):
    """<A| O1^dagger O2 |B> for every pair of spin operators (momentum K, raising for dm = 1) of every layer; A, B in the
    same sector.  For A = B and O1 = O2: the squared norm of O|B>, the total weight of the spin flip."""
    md = pair.model; assert pair.shift == (0, 0); out = []
    for r in range(md.n):
        kd = md.kinds[md.site_kind[r]]; ops = spin_operators(kd, K, '+' if dm == 1 else '-')
        for n1, O1 in ops.items():
            for n2, O2 in ops.items():
                v = pair.close(pair.step(pair.OL[r], (0, 0), r, layer_op(kd, (O1.conj().T @ O2).tocsr(), (0, 0), md.mod)), r+1)
                out.append(dict(kind='norm', layer=r, cls=n1+n2, re=float(np.real(v)), im=float(np.imag(v))))
    log('  norm^2 of the spin flip per layer (sum over the operators): ' + ' '.join(f'{sum(o["re"] for o in out if o["layer"] == r and o["cls"][0] == o["cls"][1]):.4f}' for r in range(md.n)))
    return out


if __name__ == '__main__':
    V = sys.argv[1]; ed, _slabs = _setup(V); Lx, c = int(sys.argv[2]), int(sys.argv[3]); outf = sys.argv[4]; rest = sys.argv[5:]
    opt = dict(a.split('=', 1) for a in rest if '=' in a); files = [a for a in rest if '=' not in a]; comp = opt.get('comp', 'all'); what = opt.get('what', 'bonds'); t0 = time.perf_counter()
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); res = dict(lattice=lat.name, N=lat.N, Lx=Lx, c=c, comp=comp, what=what, bra=files[0], kets=files[1:], pairs=[], diag=[])
    print(f'{lat.name}, {lat.N} spins; bra {os.path.basename(files[0])}; what = {what}', flush=True); lg = lambda s: print(s, flush=True); kop = int(opt.get('kop', 1))

    def values(pr, p):
        if what == 'spin':
            return spin_response(pr, log=lg)
        if what == 'norm':
            return spin_norms(pr, kop, log=lg)
        return (measure(pr, p, comp, log=lg) if what != 'chi' else []) + (chirality(pr, p, comp, log=lg) if what != 'bonds' else [])
    A = State(ed, model, files[0]); states = [A]
    for f in files[1:]:
        B = State(ed, model, f); states.append(B); pr = Pair(A, B); p = pr.shift[1]
        assert what == 'spin' or pr.shift[0] == 0, 'the two states must have the same S_z'
        print(f'ket {B.name}: labels bra {A.label}, ket {B.label}; operator momentum {p}' + (f'; <bra|ket> = {pr.value:+.8f}' if pr.value is not None else '') + f'   {time.perf_counter()-t0:.0f} s', flush=True)
        res['pairs'].append(dict(ket=B.name, bra=A.name, bra_label=A.label, ket_label=B.label, p=p, overlap=pr.value, values=values(pr, p), energy_bra=A.head.get('energy'), energy_ket=B.head.get('energy')))
        json.dump(res, open(outf, 'w'), indent=1)
    if int(opt.get('diag', 1)) and what != 'spin':
        for X in states:
            pr = Pair(X, X); print(f'{X.name}: <state|state> = {pr.value:.12f}   {time.perf_counter()-t0:.0f} s', flush=True)
            res['diag'].append(dict(state=X.name, label=X.label, norm2=float(np.real(pr.value)), values=values(pr, 0), energy=X.head.get('energy')))
            json.dump(res, open(outf, 'w'), indent=1)
    print(f'done, {time.perf_counter()-t0:.0f} s')
