#!/usr/bin/env python3
"""The distance-three current probe of Pro round 12 (research-outputs/2026-11-26_pro-probe-coverage-sector-cost-r12/02_RADIUS_THREE.md)
on saved SU(2) torus states: Q = ||C^z psi||^2 / (16 N) for a normalised psi.

Operator.  C^a = sum_(pairs) c_ij (S_i x S_j)^a, 4N pairs with c = +-1, the twelve per-cell terms (a, b, dx, dy, c) of the report,
cells (x, y) of an L x L torus, A=(2x,2y), B=(2x+1,2y), C=(2x,2y+1) on the doubled triangular lattice with periods (2L,0),(0,2L).
(S_i x S_j)^z = (i/2)(S_i^+ S_j^- - S_i^- S_j^+).  The report's graph is built from these coordinates; the neighbour convention is
the one under which every one of the 4N pairs has graph distance three (checked); a graph isomorphism to our torus
(kagome_torus(4,4,0), fold order) maps the pairs into our site numbering.  C transforms trivially under the full space group
(A+), so any isomorphism gives the same operator; this is checked on sampled automorphisms of our graph.

Checks of the operator (mode `check`): 4N pairs, every site in 8 of them, signed row sums zero, all distances 3, invariance under
automorphisms, and the dimer test of section 5: for a singlet-product state |d> containing a dimer {i,j} of C and |t> the same
state with that dimer in its M=0 triplet, <t|C^z|d> = -i c_ij / 2.  The exact ||C^z d||^2 of that dimer state is also given.

Contraction.  psi is converted exactly to the (S_z, k) layer engine (su2_to_u1.convert).  A single-site S^+- does not keep the
ring momentum of a layer state, so every layer operator is split into its momentum-shift components; environments carry the
label offsets (dm, dk) between bra and ket.  <psi|C^z C^z|psi> = sum_alpha <psi| J_alpha C^z |psi>: for each first pair alpha
(its two product branches) one pass from the left with channels: no second pair yet, a second pair opened (one channel per
open pair and branch), a second pair closed.  Modes of the first-pair sum:
    full   every alpha (no symmetry used)
    ring   one alpha per orbit of the ring translation (exact for a state of ring momentum K: <T J T^-1 ...> invariance), times c
    cell   one alpha per orbit of all translations, times N_cells (uses the a2 translations too, which K does not guarantee)

    probe_c3.py check                       operator checks and the dimer test (no state)
    probe_c3.py check24 [D=40]              contraction against the full vector on the 24-site torus, a random pair operator
    probe_c3.py state.pkl [mode=full,ring,cell] [device=gpu]"""
import sys, os, time, json, math, pickle, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', '..', 'dmrg'), os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', '..')):
    sys.path.insert(0, p)
import numpy as np
import edc.dmrg.layer as ed
import su2_to_u1 as cv
import su2_far as sf
import cross_k as ck
from torus_layers import kagome_torus

TERMS = [('A', 'B', -2, 1, -1), ('A', 'B', -1, -1, 1), ('A', 'B', 0, 1, 1), ('A', 'B', 1, -1, -1),
         ('A', 'C', -1, -1, 1), ('A', 'C', -1, 1, -1), ('A', 'C', 1, -2, -1), ('A', 'C', 1, 0, 1),
         ('B', 'C', -1, 0, 1), ('B', 'C', 0, 1, -1), ('B', 'C', 1, -2, -1), ('B', 'C', 2, -1, 1)]


# ------------------------------------------------------------------ small graphs (no networkx on the cluster)
class Graph:
    def __init__(self, n):
        self.n = n; self.adj = [set() for _ in range(n)]

    def add_edge(self, a, b):
        self.adj[a].add(b); self.adj[b].add(a)

    def has_edge(self, a, b):
        return b in self.adj[a]

    def edges(self):
        return [(a, b) for a in range(self.n) for b in self.adj[a] if a < b]

    def degree(self):
        return {a: len(self.adj[a]) for a in range(self.n)}

    def dist(self, a, b):
        seen = {a: 0}; fr = [a]
        while fr:
            nx_ = []
            for u in fr:
                for v in self.adj[u]:
                    if v not in seen:
                        seen[v] = seen[u] + 1; nx_.append(v)
            fr = nx_
        return seen.get(b)


def isomorphisms(G1, G2, rng=None, limit=1):
    """Backtracking search for bijections preserving adjacency (BFS order of G1); rng shuffles candidates (random samples)."""
    order = []; seen = {0}; fr = [0]
    while fr:
        u = fr.pop(0); order.append(u)
        for v in sorted(G1.adj[u]):
            if v not in seen:
                seen.add(v); fr.append(v)
    found = []

    def rec(k, m, used):
        if len(found) >= limit:
            return
        if k == len(order):
            found.append(dict(m)); return
        u = order[k]; mapped_nb = [m[v] for v in G1.adj[u] if v in m]
        cands = set(G2.adj[mapped_nb[0]]) if mapped_nb else set(range(G2.n))
        cands = [x for x in cands if x not in used and all(G2.has_edge(x, y) for y in mapped_nb)]
        if rng is not None:
            rng.shuffle(cands)
        else:
            cands.sort()
        for x in cands:
            # neighbours of u already mapped must be exactly the mapped neighbours of x among used
            m[u] = x; used.add(x); rec(k+1, m, used); used.discard(x); del m[u]
            if len(found) >= limit:
                return
    rec(0, {}, set())
    return found


# ------------------------------------------------------------------ the operator
def report_graph(L, diag):
    """Sites and bonds of the report's L x L kagome torus; diag = the third neighbour direction of the doubled triangular lattice."""
    idx, pos = {}, {}
    for x in range(L):
        for y in range(L):
            for s, (a, b) in (('A', (2*x, 2*y)), ('B', (2*x+1, 2*y)), ('C', (2*x, 2*y+1))):
                idx[(s, x, y)] = len(idx); pos[(a % (2*L), b % (2*L))] = idx[(s, x, y)]
    G = Graph(len(idx))
    for (a, b), i in pos.items():
        for da, db in ((1, 0), (0, 1), diag):
            j = pos.get(((a+da) % (2*L), (b+db) % (2*L)))
            if j is not None:
                G.add_edge(i, j)
    terms = [(idx[(sa, x, y)], idx[(sb, (x+dx) % L, (y+dy) % L)], c) for x in range(L) for y in range(L) for (sa, sb, dx, dy, c) in TERMS]
    trans = [{idx[(s, x, y)]: idx[(s, (x+u) % L, (y+v) % L)] for (s, x, y) in idx} for (u, v) in ((1, 0), (0, 1))]
    return G, terms, trans


def _canon(terms):
    out = {}
    for i, j, c in terms:
        k, s = ((i, j), 1) if i < j else ((j, i), -1)
        out[k] = out.get(k, 0) + s*c
    return {k: v for k, v in out.items() if v}


def build_operator(lat, L, log=print):
    """(terms in our numbering, ring translation, all translations (as permutations), checks)."""
    N = lat.N; G_our = Graph(N)
    for a, b, J in lat.global_bonds():
        G_our.add_edge(int(a), int(b))
    chosen = None
    for diag in ((1, -1), (1, 1)):
        G, terms, trans = report_graph(L, diag)
        if all(d == 4 for d in dict(G.degree()).values()):
            dist = [G.dist(i, j) for i, j, c in terms]
            log(f'  report graph with third neighbour {diag}: pair distances {sorted(set(dist))}')
            if set(dist) == {3}:
                chosen = (diag, G, terms, trans)
    assert chosen is not None, 'no neighbour convention gives distance three for every pair'
    diag, G, terms, trans = chosen
    m = isomorphisms(G, G_our)[0]
    T = [(m[i], m[j], c) for i, j, c in terms]
    chk = {}
    chk['pairs'] = len(T); assert len(T) == 4*N
    touch = np.zeros(N, int); row = np.zeros(N, int)
    for i, j, c in T:
        touch[i] += 1; touch[j] += 1; row[i] += c; row[j] -= c
    chk['touch'] = sorted(set(touch.tolist())); chk['row_sums'] = sorted(set(row.tolist()))
    assert chk['touch'] == [8] and chk['row_sums'] == [0]
    chk['distances_our_graph'] = sorted({G_our.dist(i, j) for i, j, c in T})
    assert chk['distances_our_graph'] == [3]
    C0 = _canon(T); bad = 0; nauto = 0
    rng = np.random.default_rng(11)
    for _ in range(60):                                                # random automorphisms of our graph
        g = isomorphisms(G_our, G_our, rng=rng)[0]; nauto += 1
        if _canon([(g[i], g[j], c) for i, j, c in T]) != C0:
            bad += 1
    chk['automorphisms_checked'] = nauto; chk['automorphisms_changing_C'] = bad
    assert bad == 0, 'C is not invariant under the automorphisms of our graph'
    # translations in our numbering: the report's translations carried over by the isomorphism; the ring translation of our lattice
    trans_our = [{m[i]: m[t[i]] for i in t} for t in trans]
    off = lat.offset; pos = {}
    for l, ys in enumerate(lat.layers):
        for a, y in enumerate(ys):
            pos[(l, y)] = int(off[l]+a)
    ring = {pos[(l, y)]: pos[(l, (y+1) % lat.c)] for (l, y) in pos}
    for g, name in ((ring, 'ring'),) + tuple((t, f'translation{u}') for u, t in enumerate(trans_our)):
        assert all(G_our.has_edge(g[a], g[b]) for a, b in G_our.edges()), f'{name} is not an automorphism'
        assert _canon([(g[i], g[j], c) for i, j, c in T]) == C0, f'C not invariant under {name}'
    chk['third_neighbour'] = list(diag)
    return T, ring, trans_our, chk


def dimer_test(T, N, which=0):
    """<t|C^z|d> for a singlet-product state containing the pair T[which], and ||C^z d||^2 of that state (exact, small algebra)."""
    i0, j0, c0 = T[which]; rest = [s for s in range(N) if s not in (i0, j0)]
    dimers = [(i0, j0)] + [(rest[2*k], rest[2*k+1]) for k in range(len(rest)//2)]
    where = {}
    for d, (a, b) in enumerate(dimers):
        where[a] = (d, 0); where[b] = (d, 1)
    sp = np.array([[0, 1], [0, 0]], float); sm = sp.T; I2 = np.eye(2)
    s = np.array([0, 1, -1, 0])/math.sqrt(2)                          # (|ud> - |du>)/sqrt2, slot 0 first, basis uu, ud, du, dd
    one = lambda op, slot: np.kron(op, I2) if slot == 0 else np.kron(I2, op)
    vec = {}
    for i, j, c in T:
        (di, si), (dj, sj) = where[i], where[j]
        if di == dj:
            v = 0.5j*c*((one(sp, si) @ one(sm, sj)) - (one(sm, si) @ one(sp, sj))) @ s; key = (di,)
        else:
            a, b = (di, dj) if di < dj else (dj, di)
            vi = lambda op: one(op, si) @ s; vj = lambda op: one(op, sj) @ s
            t1 = np.kron(vi(sp), vj(sm)) if di < dj else np.kron(vj(sm), vi(sp))
            t2 = np.kron(vi(sm), vj(sp)) if di < dj else np.kron(vj(sp), vi(sm))
            v = 0.5j*c*(t1 - t2); key = (a, b)
        vec[key] = vec.get(key, 0) + v
    t0 = np.array([0, 1, 1, 0])/math.sqrt(2)
    amp = complex(np.vdot(t0, vec.get((0,), np.zeros(4))))
    return dict(pair=[int(i0), int(j0)], c=int(c0), t_Cz_d=[amp.real, amp.imag], expected=[0.0, -c0/2],
                norm2=float(sum(np.vdot(v, v).real for v in vec.values())))


# ------------------------------------------------------------------ contraction
class Contractor:
    def __init__(self, eng, model, xp):
        self.xp = xp; self.model = model; self.n = model.n; self.mod = model.mod
        S = ck.State(ed, model, eng); self.label = S.label
        self.blocks = []; self.byleft = []
        for r in range(self.n):
            B = {k: xp.asarray(v) for k, v in S.blocks(r).items()}; self.blocks.append(B)
            bl = {}
            for (i, q), T in B.items():
                bl.setdefault(i, []).append((q, T))
            self.byleft.append(bl)
        self.lat = model.lat; self.off = [int(o) for o in self.lat.offset]; self._ops = {}; self.steps = 0

    def add(self, a, b):
        return (a[0]+b[0], (a[1]+b[1]) % self.mod)

    def layer_op(self, r, ops):
        """ops: tuple of (global site, comp) in operator order (leftmost acts last).  Returns {q_in: [(q_out, matrix)]} or None."""
        if not ops:
            return None
        key = (r, ops)
        if key not in self._ops:
            kd = self.model.kinds[self.model.site_kind[r]]; d = kd.S; M = np.eye(d)
            for g, comp in ops:
                a = g - self.off[r]; assert 0 <= a < kd.n
                M = M @ kd.op(comp, a).toarray()
            W = kd.Ur.conj().T @ M @ kd.Ur; out = {}
            for qi, ii in kd.blocks.items():
                for qo, io in kd.blocks.items():
                    sub = W[np.ix_(io, ii)]
                    if np.abs(sub).max() > 1e-13:
                        out.setdefault((int(qi[0]), int(qi[1]) % self.mod), []).append(((int(qo[0]), int(qo[1]) % self.mod), self.xp.asarray(sub)))
            self._ops[key] = out
        return self._ops[key]

    def step(self, E, r, op):
        xp = self.xp; B = self.blocks[r]; new = {}; self.steps += 1
        for (ia, ib), X0 in E.items():
            for q, Tk in self.byleft[r].get(ib, ()):
                outs = [(q, None)] if op is None else op.get(q, ())
                if not outs:
                    continue
                Di, nq, Dj = Tk.shape; X = (X0 @ Tk.reshape(Di, nq*Dj)).reshape(X0.shape[0], nq, Dj); jb = self.add(ib, q)
                for q2, Bm in outs:
                    Tb = B.get((ia, q2))
                    if Tb is None:
                        continue
                    Y = X if Bm is None else xp.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
                    val = Tb.reshape(-1, Tb.shape[2]).T @ Y.reshape(-1, Dj); ja = self.add(ia, q2)
                    new[(ja, jb)] = new[(ja, jb)] + val if (ja, jb) in new else val
        return new

    def step_many(self, Es, r, op):
        """The same step for many environments (channels) at once: blocks with one (bra, ket) label pair are stacked and every
        product is one batched matrix product."""
        xp = self.xp; B = self.blocks[r]; groups = {}; self.steps += len(Es)
        for n, E in enumerate(Es):
            for k, X in E.items():
                groups.setdefault(k, []).append((n, X))
        out = [{} for _ in Es]
        for (ia, ib), lst in groups.items():
            idx = [n for n, _ in lst]; S = xp.stack([X for _, X in lst]); m, DA, Di = S.shape
            for q, Tk in self.byleft[r].get(ib, ()):
                outs = [(q, None)] if op is None else op.get(q, ())
                if not outs:
                    continue
                _, nq, Dj = Tk.shape; X = (S.reshape(m*DA, Di) @ Tk.reshape(Di, nq*Dj)).reshape(m, DA, nq, Dj); jb = self.add(ib, q)
                for q2, Bm in outs:
                    Tb = B.get((ia, q2))
                    if Tb is None:
                        continue
                    Y = X if Bm is None else xp.tensordot(Bm, X, axes=([1], [2])).transpose(1, 2, 0, 3)
                    val = Tb.reshape(-1, Tb.shape[2]).T @ Y.reshape(m, -1, Dj); ja = self.add(ia, q2)
                    for t_, n in enumerate(idx):
                        d = out[n]; d[(ja, jb)] = d[(ja, jb)] + val[t_] if (ja, jb) in d else val[t_]
        return out

    def step_ops(self, E, r, ops):
        """One environment, several layer operators (the channels opened at layer r): the product with the ket block once."""
        xp = self.xp; B = self.blocks[r]; out = [{} for _ in ops]; self.steps += len(ops)
        for (ia, ib), X0 in E.items():
            for q, Tk in self.byleft[r].get(ib, ()):
                Di, nq, Dj = Tk.shape; X = None; jb = self.add(ib, q)
                for n, op in enumerate(ops):
                    outs = [(q, None)] if op is None else op.get(q, ())
                    for q2, Bm in outs:
                        Tb = B.get((ia, q2))
                        if Tb is None:
                            continue
                        if X is None:
                            X = (X0 @ Tk.reshape(Di, nq*Dj)).reshape(X0.shape[0], nq, Dj)
                        Y = X if Bm is None else xp.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
                        val = Tb.reshape(-1, Tb.shape[2]).T @ Y.reshape(-1, Dj); ja = self.add(ia, q2); d = out[n]
                        d[(ja, jb)] = d[(ja, jb)] + val if (ja, jb) in d else val
        return out

    def step_chan(self, A, r, op):
        """Channels as an array axis: A = {(ia, ib): array (n, DA, DB)} (zero where a channel has no such block); one batched
        product per (bra block, ket block, layer label)."""
        xp = self.xp; B = self.blocks[r]; new = {}
        for (ia, ib), S in A.items():
            m, DA, Di = S.shape
            for q, Tk in self.byleft[r].get(ib, ()):
                outs = [(q, None)] if op is None else op.get(q, ())
                if not outs:
                    continue
                _, nq, Dj = Tk.shape; X = (S.reshape(m*DA, Di) @ Tk.reshape(Di, nq*Dj)).reshape(m, DA, nq, Dj); jb = self.add(ib, q)
                for q2, Bm in outs:
                    Tb = B.get((ia, q2))
                    if Tb is None:
                        continue
                    Y = X if Bm is None else xp.tensordot(Bm, X, axes=([1], [2])).transpose(1, 2, 0, 3)
                    val = Tb.reshape(-1, Tb.shape[2]).T @ Y.reshape(m, -1, Dj); ja = self.add(ia, q2)
                    new[(ja, jb)] = new[(ja, jb)] + val if (ja, jb) in new else val
        self.steps += 1
        return new

    HOST = os.environ.get('PROBE_HOST_CHAN', '0') == '1'                   # channel environments in host memory (large D)
    CHUNK = int(os.environ.get('PROBE_CHUNK', '24'))

    def _chan(self, A, r, op):
        """step_chan on the device; with HOST the channels live on the host and go to the device CHUNK at a time."""
        if not self.HOST:
            return self.step_chan(A, r, op)
        xp = self.xp; m = next(iter(A.values())).shape[0] if A else 0; parts = []
        for s in range(0, m, self.CHUNK):
            Ad = {k: xp.asarray(v[s:s+self.CHUNK]) for k, v in A.items()}
            R = self.step_chan(Ad, r, op); parts.append({k: xp.asnumpy(v) for k, v in R.items()}); del Ad, R
            xp.get_default_memory_pool().free_all_blocks()
        out = {}
        for k in set().union(*parts) if parts else ():
            ref = next(p[k] for p in parts if k in p)
            out[k] = np.concatenate([p[k] if k in p else np.zeros((min(self.CHUNK, m - i*self.CHUNK),) + ref.shape[1:], dtype=ref.dtype) for i, p in enumerate(parts)])
        return out

    def _select(self, A, sel):
        if self.HOST:
            sel = np.asarray(sel)
        return {k: v[sel] for k, v in A.items()}

    def _concat(self, A, n_a, Bl, n_b):
        xp = np if self.HOST else self.xp; out = {}
        for k in set(A) | set(Bl):
            a = A.get(k); b = Bl.get(k); ref = a if a is not None else b
            a = a if a is not None else xp.zeros((n_a,) + ref.shape[1:], dtype=ref.dtype)
            b = b if b is not None else xp.zeros((n_b,) + ref.shape[1:], dtype=ref.dtype)
            out[k] = xp.concatenate([a, b])
        return out

    def first_pair_pass_vec(self, a_ops, a_coef, beta):
        """As first_pair_pass, with the open second-pair channels as one array axis; channels opened or closed with the same layer
        operator are handled together."""
        xp = self.xp
        lay = lambda g: next(l for l in range(self.n) if self.off[l] <= g < self.off[l] + len(self.lat.layers[l]))
        aL = {}
        for g, cmp_ in a_ops:
            aL.setdefault(lay(g), []).append((g, cmp_))
        info = []
        for b, (cf, ops) in enumerate(beta):
            ls = [lay(g) for g, _ in ops]; lo, hi = min(ls), max(ls)
            first = tuple((g, c_) for (g, c_), l in zip(ops, ls) if l == lo); last = tuple((g, c_) for (g, c_), l in zip(ops, ls) if l == hi)
            info.append((cf, lo, hi, first, last))
        E0 = self.start(); E2 = {}; act = []; A = {}
        for r in range(self.n):
            ar = tuple(aL.get(r, ())); opa = self.layer_op(r, ar)
            newE2 = self.step(E2, r, opa) if E2 else {}
            cont = [i for i, b in enumerate(act) if info[b][2] != r]; clos = [i for i, b in enumerate(act) if info[b][2] == r]
            newA = self._chan(self._select(A, cont if self.HOST else xp.asarray(cont)), r, opa) if cont else {}
            newact = [act[i] for i in cont]
            groups = {}
            for i in clos:
                groups.setdefault(info[act[i]][4], []).append(i)
            for last, ii in groups.items():
                R = self._chan(self._select(A, ii if self.HOST else xp.asarray(ii)), r, self.layer_op(r, ar + last))
                w = np.asarray([info[act[i]][0] for i in ii], dtype=complex)
                for k_, v in R.items():
                    s_ = xp.asarray(np.tensordot(w, v, axes=1)) if self.HOST else xp.tensordot(xp.asarray(w), v, axes=1)
                    newE2[k_] = newE2[k_] + s_ if k_ in newE2 else s_
            st = [b for b in range(len(info)) if info[b][1] == r]; og = {}
            for b in st:
                og.setdefault(info[b][3], []).append(b)
            keys = list(og); res = self.step_ops(E0, r, [self.layer_op(r, ar + k) for k in keys] + [opa])
            for k, Es in zip(keys, res[:-1]):
                both = [b for b in og[k] if info[b][2] == r]; open_ = [b for b in og[k] if info[b][2] != r]
                if both:
                    w = sum(info[b][0] for b in both)
                    for k_, v in Es.items():
                        newE2[k_] = newE2[k_] + w*v if k_ in newE2 else w*v
                if open_:
                    add = {k_: (np.broadcast_to(xp.asnumpy(v), (len(open_),) + v.shape).copy() if self.HOST else xp.broadcast_to(v, (len(open_),) + v.shape).copy()) for k_, v in Es.items()}
                    newA = self._concat(newA, len(newact), add, len(open_)); newact += open_
            E0 = res[-1]; A = newA; act = newact; E2 = newE2
        return a_coef*self.close(E2)

    def start(self):
        return {((0, 0), (0, 0)): self.xp.ones((1, 1), dtype=complex)}

    def close(self, E):
        X = E.get((self.label, self.label))
        return complex(X[0, 0]) if X is not None else 0j

    def norm2(self):
        E = self.start()
        for r in range(self.n):
            E = self.step(E, r, None)
        return self.close(E)

    def first_pair_pass(self, a_ops, a_coef, beta):
        """<psi| (a_coef * prod a_ops) * sum_beta |psi>; a_ops: [(site, comp)], beta: list of (coef, [(site, comp), (site, comp)])."""
        lay = lambda g: next(l for l in range(self.n) if self.off[l] <= g < self.off[l] + len(self.lat.layers[l]))
        aL = {}
        for g, cmp_ in a_ops:
            aL.setdefault(lay(g), []).append((g, cmp_))
        starts = {}
        for b, (cf, ops) in enumerate(beta):
            ls = [lay(g) for g, _ in ops]; starts.setdefault(min(ls), []).append((b, cf, ops, ls))
        E0 = self.start(); E1 = {}; E2 = {}
        xp = self.xp
        def acc(dst, src, cf):
            for k_, v in src.items():
                dst[k_] = dst[k_] + cf*v if k_ in dst else cf*v
        for r in range(self.n):
            ar = tuple(aL.get(r, ())); opa = self.layer_op(r, ar)
            # channels that continue over layer r (one batched step) and those that close here (their own operators)
            cont = [k for k, (cf, ops, ls, E) in E1.items() if max(ls) != r]
            closing = [k for k, (cf, ops, ls, E) in E1.items() if max(ls) == r]
            if E2:
                cont_envs = [E2] + [E1[k][3] for k in cont]
                res = self.step_many(cont_envs, r, opa); newE2 = res[0]; res = res[1:]
            else:
                res = self.step_many([E1[k][3] for k in cont], r, opa) if cont else []; newE2 = {}
            newE1 = {k: E1[k][:3] + (E_,) for k, E_ in zip(cont, res)}
            for k in closing:
                cf, ops, ls, E = E1[k]; sec = tuple((g, c_) for (g, c_), l in zip(ops, ls) if l == r)
                acc(newE2, self.step(E, r, self.layer_op(r, ar + sec)), cf)
            # channels opened at layer r and E0 itself: one product of E0 with each ket block, several operators
            st = starts.get(r, ())
            opl = [self.layer_op(r, ar + tuple((g, c_) for (g, c_), l in zip(ops, ls) if l == r)) for b, cf, ops, ls in st] + [opa]
            res = self.step_ops(E0, r, opl)
            for (b, cf, ops, ls), Es in zip(st, res[:-1]):
                if max(ls) == r:
                    acc(newE2, Es, cf)
                else:
                    newE1[b] = (cf, ops, ls, Es)
            E0 = res[-1]; E1, E2 = newE1, newE2
        return a_coef*self.close(E2)


VEC = os.environ.get('PROBE_VEC', '1') == '1'


def branches(T):
    """J^z_ij = (i/2)(S_i^+ S_j^- - S_i^- S_j^+), times c: two product branches per pair."""
    out = []
    for i, j, c in T:
        out.append((0.5j*c, [(i, '+'), (j, '-')])); out.append((-0.5j*c, [(i, '-'), (j, '+')]))
    return out


def czcz(con, T, alphas, weight, log=print):
    """sum over the chosen first pairs (each times its weight) of <psi| J_alpha C^z |psi>."""
    beta = branches(T); tot = 0j; t0 = time.perf_counter()
    for n_, (i, j, c) in enumerate(alphas):
        for cf, ops in ((0.5j*c, [(i, '+'), (j, '-')]), (-0.5j*c, [(i, '-'), (j, '+')])):
            tot += weight*(con.first_pair_pass_vec(ops, cf, beta) if VEC else con.first_pair_pass(ops, cf, beta))
        if n_ % 8 == 0:
            log(f'    first pair {n_+1}/{len(alphas)}: running sum {tot.real:.12f}{tot.imag:+.1e}i, {time.perf_counter()-t0:.0f} s, {con.steps} layer steps')
    return tot


def orbit_reps(T, gens):
    """One pair per orbit of the group generated by the permutations gens (canonical oriented pairs)."""
    C0 = {(i, j): c for i, j, c in T}; seen = set(); reps = []
    for i, j, c in T:
        if (i, j) in seen:
            continue
        orb = {(i, j)}; frontier = [(i, j)]
        while frontier:
            a, b = frontier.pop()
            for g in gens:
                x = (g[a], g[b])
                if x not in orb:
                    orb.add(x); frontier.append(x)
        seen |= orb; reps.append(((i, j, c), len(orb)))
    return reps


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a); args = [a for a in sys.argv[1:] if '=' not in a]
    log = lambda s: print(s, flush=True); out = {}
    if args[0] == 'check':
        lat = kagome_torus(4, 4, 0, ed=ed); T, ring, trans, chk = build_operator(lat, 4, log); out['checks'] = chk
        log(f'operator checks: {chk}')
        out['dimer'] = [dimer_test(T, lat.N, w) for w in (0, 5, 77, 191)]
        for d in out['dimer']:
            log(f'  dimer test pair {d["pair"]} c={d["c"]}: <t|C^z|d> = {d["t_Cz_d"][0]:+.12f}{d["t_Cz_d"][1]:+.12f}i, expected {d["expected"][1]:+.1f}i; ||C^z d||^2 = {d["norm2"]:.12f}')
        json.dump(out, open(kw.get('out', 'probe_check.json'), 'w'), indent=1); sys.exit()
    xp = np
    if kw.get('device', 'gpu') == 'gpu':
        import cupy as cp; xp = cp
    if args[0] == 'check24':
        import edc.dmrg.vector as vec
        lat = kagome_torus(2, 4, ed=ed); smodel = sf.SU2ModelFar(lat); D = int(kw.get('D', 40))
        E, e2, rows, _ = sf.run(lat, D, 0, 0, sweeps=6, extra=4, log=lambda s: None)
        eng, model = cv.convert(dict(T=e2.T, Dims=e2.D, labels=e2.labels, S2=0, K=0), lat, smodel)
        rng = np.random.default_rng(7); N = lat.N
        pairs = set()
        while len(pairs) < 40:
            i, j = rng.choice(N, 2, replace=False); pairs.add((int(i), int(j)))
        T = [(i, j, int(rng.choice([-1, 1]))) for i, j in sorted(pairs)]
        con = Contractor(eng, model, xp); nrm = con.norm2()
        val = czcz(con, T, T, 1.0, log)
        v = vec.to_vector(eng); codes = vec.sector_states(N, N//2); v = v/np.linalg.norm(v)
        w = np.zeros_like(v)
        for i, j, c in T:
            for (a, b, cf) in ((i, j, 0.5j*c), (j, i, -0.5j*c)):              # (i/2) c S_a^+ S_b^- with (a,b) = (i,j), then -(i/2) c S_j^+ S_i^-
                sel = (((codes >> a) & 1) == 0) & (((codes >> b) & 1) == 1)
                w[np.searchsorted(codes, codes[sel] ^ ((1 << a) | (1 << b)))] += cf*v[sel]
        ref = np.vdot(w, w)
        log(f'24 sites, D={D}: <psi|psi> {nrm.real:.15f}; ||C^z psi||^2 contraction {val.real:.15f}{val.imag:+.1e}i, full vector {ref.real:.15f}; difference {abs(val - ref):.2e}')
        out = dict(D=D, norm=nrm.real, contraction=[val.real, val.imag], full_vector=ref.real, difference=abs(val-ref))
        json.dump(out, open(kw.get('out', 'probe_check24.json'), 'w'), indent=1); sys.exit()
    S = pickle.load(open(args[0], 'rb')); lat = kagome_torus(S['c'], S['L'], S['t'], ed=ed); assert (S['c'], S['L'], S['t']) == (4, 4, 0)
    t0 = time.perf_counter(); T, ring, trans, chk = build_operator(lat, 4, log)
    eng, model = cv.convert(S, lat); log(f'{os.path.basename(args[0])}: S2={S["S2"]} K={S["K"]} D={S["D"]}; converted, {time.perf_counter()-t0:.0f} s')
    if xp is not np:
        pool = xp.get_default_memory_pool()
    con = Contractor(eng, model, xp); nrm = con.norm2().real; N = lat.N
    out = dict(state=os.path.basename(args[0]), S2=S['S2'], K=S['K'], D=S['D'], E=S['E'], norm=nrm, checks=chk, results={})
    log(f'  <psi|psi> = {nrm:.15f}')
    for mode in kw.get('mode', 'ring').replace(':', ',').split(','):               # ':' also separates (sbatch --export splits at commas)
        t1 = time.perf_counter(); s0 = con.steps
        if mode == 'orbit':                                                # v_alpha for one pair and its images: ring (exact), a1/a2 cells
            beta = branches(T); i0, j0, c0 = T[0]; imgs = [('alpha', (i0, j0))]
            for name, g in (('ring', ring), ('translation_a', trans[0]), ('translation_b', trans[1])):
                imgs.append((name, (g[i0], g[j0])))
            cmap = {(i, j): c for i, j, c in T}; vals = {}
            for name, (i, j) in imgs:
                c = cmap[(i, j)]; v = 0j
                for cf, ops in ((0.5j*c, [(i, '+'), (j, '-')]), (-0.5j*c, [(i, '-'), (j, '+')])):
                    v += con.first_pair_pass_vec(ops, cf, beta) if VEC else con.first_pair_pass(ops, cf, beta)
                vals[name] = [v.real/nrm, v.imag/nrm]
                log(f'  orbit check {name} pair ({i},{j}) c={c}: <psi|J_alpha C^z|psi> = {v.real/nrm:.15f}{v.imag/nrm:+.2e}i')
            out['results']['orbit'] = dict(values=vals, seconds=time.perf_counter()-t1)
            json.dump(out, open(kw.get('out', os.path.basename(args[0]).replace('.pkl', '_probe.json')), 'w'), indent=1)
            continue
        if mode == 'full':
            al = [(t, 1.0) for t in T]
        elif mode == 'ring':
            al = [(t, float(k)) for t, k in orbit_reps(T, [ring])]
        else:
            al = [(t, float(k)) for t, k in orbit_reps(T, [ring] + trans)]
        if 'alphas' in kw:                                                     # a slice of the first pairs (split one D over several jobs)
            a0, a1 = (int(x) for x in kw['alphas'].split(':')); al = al[a0:a1]
        tot = 0j
        for w_ in sorted({k for _, k in al}):
            tot += czcz(con, T, [t for t, k in al if k == w_], w_, log)
        Q = tot.real/nrm/(16*N)
        rec = dict(first_pairs=len(al), alphas=kw.get('alphas'), Cz2=tot.real/nrm, Cz2_imag=tot.imag/nrm, Q=Q, seconds=time.perf_counter()-t1, layer_steps=con.steps-s0)
        if xp is not np:
            rec['device_reserved_GiB'] = pool.total_bytes()/2**30
        out['results'][mode] = rec
        log(f'  mode {mode}: {len(al)} first pairs, <(C^z)^2> = {tot.real/nrm:.12f} (imag {tot.imag/nrm:+.1e}), Q = ||C^z psi||^2/(16N) = {Q:.12f}; {rec["seconds"]:.0f} s, {rec["layer_steps"]} layer steps')
        json.dump(out, open(kw.get('out', os.path.basename(args[0]).replace('.pkl', '_probe.json')), 'w'), indent=1)
