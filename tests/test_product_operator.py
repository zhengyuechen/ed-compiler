#!/usr/bin/env python3
"""SubEngine.product_operator on the 12-site kagome torus against explicit operators in the full S_z = 0 basis.

Sectors: translations at Gamma, translations at M (characters +-1), and translations x C3 with a complex character
(complex arithmetic).  Operators, summed over the sector group: S^z_a (1/4 - S_b.S_c) on a triple that is not a triangle,
a random non-Hermitian product with z, + and - factors, the scalar chirality S_a.(S_b x S_c) of a triangle (times i in
the real sectors), and a four-spin ring-like term S^+_a S^-_b S^+_c S^-_d.  Checks (the symmetric basis is orthonormal, so
the sector matrix is the full operator restricted to the invariant subspace up to a unitary change of basis):
  dim = tr P; tr(P W) = tr(W_sector) for words W in H and O; product_operator(O^+) = product_operator(O)^+ elementwise;
  accumulate adds.  Device: PROBE_DEVICE=gpu (default cpu)."""
import os, sys, math, cmath, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench', 'spectra'))
import numpy as np, scipy.sparse as sps
import edc.lattice.clusters as L, edc.ed.sub as edc_sub
import corr_tools as ct

DEV = os.environ.get('PROBE_DEVICE', 'cpu')
cl = L.LatticeCluster('kagome', (2, 0), (0, 2)); N = cl.N; geo = ct.geometry(cl); G = ct.space_group(cl)
rng = np.random.default_rng(7)


class Group:
    """Present a list of site permutations with characters to SubEngine (one 1D irrep)."""
    def __init__(self, cl, perms, chars):
        assert list(perms[0]) == list(range(cl.N))
        self._cl, self._perms, self._chars = cl, [list(p) for p in perms], list(chars)

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def group(self, k, irrep='X0', ops=None, allowed=None):
        return self._perms, self._chars, ['E']


# ---------------------------------------------------------------- full S_z = 0 basis
states = [s for s in range(2**N) if bin(s).count('1') == N//2]
where = {s: n for n, s in enumerate(states)}
one = {'z': sps.csr_matrix(np.diag([-0.5, 0.5])), '+': sps.csr_matrix(np.array([[0, 0], [1.0, 0]])),
       '-': sps.csr_matrix(np.array([[0, 1.0], [0, 0]]))}


def full_op(terms):
    """Dense matrix of sum_t c_t prod S^o_a (o in z + -) on the S_z = 0 states (bit a of the index = site a, 1 = up)."""
    M = sps.csr_matrix((2**N, 2**N), dtype=complex)
    for c, ops in terms:
        f = dict(ops); out = sps.identity(1, dtype=complex, format='csr')
        for s in range(N-1, -1, -1):
            out = sps.kron(out, one[f[s]] if s in f else sps.identity(2), format='csr')
        M = M + c*out
    return M[states][:, states].toarray()


def heis_terms():
    t = []
    for i, j in cl.bonds(1):
        t += [(1.0, [(i, 'z'), (j, 'z')]), (0.5, [(i, '+'), (j, '-')]), (0.5, [(i, '-'), (j, '+')])]
    return t


def perm_matrix(p):
    U = np.zeros((len(states), len(states)))
    for n, s in enumerate(states):
        t = 0
        for a in range(N):
            if (s >> a) & 1:
                t |= 1 << p[a]
        U[where[t], n] = 1.0
    return U


def symmetrise(terms, perms, chars=None):
    """sum_g chi_g g(O) (chi = 1 if None): invariant under the group when chi = 1."""
    out = []
    for gi, p in enumerate(perms):
        w = 1.0 if chars is None else chars[gi]
        out += [(w*c, [(p[a], o) for a, o in ops]) for c, ops in terms]
    return [(c, list(k)) for k, c in edc_sub.collect_terms(out).items()]


def dagger(terms):
    sw = {'z': 'z', '+': '-', '-': '+'}
    return [(np.conj(c), [(a, sw[o]) for a, o in ops]) for c, ops in terms]


def B_term(a, b, c):
    t = [(0.25, [(a, 'z')])]
    for al in 'xyz':
        t += edc_sub.expand_product(-1.0, [(a, 'z'), (b, al), (c, al)])
    return t


def chirality(a, b, c):
    t = []
    for (x, y, z), sg in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1)):
        comp = 'xyz'
        t += edc_sub.expand_product(sg, [(a, comp[x]), (b, comp[y]), (c, comp[z])])
    return t


# ---------------------------------------------------------------- sectors
trans = [(p, ij) for p, ij, nm in G if nm == 'E']
sectors = []
sectors.append(('Gamma', [p for p, _ in trans], [1.0]*len(trans)))
kM = (math.pi, 0.0)
sectors.append(('M', [p for p, _ in trans], [math.cos(kM[0]*i+kM[1]*j) for _, (i, j) in trans]))
c3 = []
for p, ij, nm in G:
    kind, _ = ct.classify(cl, nm)
    if kind in ('E', 'C3') and ij == (0, 0):
        R = ct.cart_op(cl, nm); m = int(round(math.degrees(math.atan2(R[1, 0], R[0, 0]))/120.0)) % 3
        c3.append((nm, m))
pc = [(p, cmath.exp(2j*math.pi*dict(c3)[nm]/3)) for p, ij, nm in G if nm in dict(c3)]
pc.sort(key=lambda z: tuple(z[0]) != tuple(range(N)))
sectors.append(('Gamma x C3, character omega', [p for p, _ in pc], [w for _, w in pc]))

Hf = full_op(heis_terms())
tri = geo['tris'][0]
far = None
for a, b, c in itertools.permutations(range(N), 3):
    if not any(set((a, b, c)) == set(t) for t in geo['tris']) and (min(b, c), max(b, c)) not in set(cl.bonds(1)):
        far = (a, b, c); break
quad = tuple(rng.choice(N, 4, replace=False).tolist())

checked = 0
for name, perms, chars in sectors:
    e = edc_sub.SubEngine(cl.heisenberg(1.0, 0.0), N//2, Group(cl, perms, chars), (0.0, 0.0), 'X0', 0, device=DEV)
    xp = e.xp
    real = e.real
    ops = {
        'Sz(1/4-S.S) far triple': B_term(*far),
        'random z+- product': [(complex(rng.normal(), 0 if real else rng.normal()), [(far[0], 'z'), (far[1], '+'), (far[2], '-')]),
                               (rng.normal(), [(quad[0], '+'), (quad[1], '-')])],
        'scalar chirality': [((1j if real else 1.0)*c, o) for c, o in chirality(*tri)],
        'ring S+S-S+S-': [(0.7, [(quad[0], '+'), (quad[1], '-'), (quad[2], '+'), (quad[3], '-')])],
    }
    Us = [perm_matrix(p) for p in perms]
    Ppos = sum(w*U for w, U in zip(chars, Us))/len(Us)
    Pneg = sum(np.conj(w)*U for w, U in zip(chars, Us))/len(Us)
    assert abs(np.trace(Ppos).real-e.dim) < 1e-9, (name, np.trace(Ppos), e.dim)
    dt = np.float64 if real else np.complex128
    def dense(apply):
        M = np.zeros((e.dim, e.dim), dtype=dt)
        for col in range(e.dim):
            u = np.zeros(e.dim, dtype=dt); u[col] = 1.0                 # contiguous unit vector
            y = xp.zeros(e.dim, dtype=dt); apply(xp.asarray(u), y)
            M[:, col] = y.get() if DEV == 'gpu' else y
        return M
    Hs = dense(lambda x, y: e.matvec(x, y))
    for oname, terms in ops.items():
        # the sector group's images of the operator (all phases 1: an invariant operator)
        T = symmetrise(terms, perms)
        if real:
            assert all(abs(complex(c).imag) < 1e-12 for c, _ in T), oname
            T = [(complex(c).real, o) for c, o in T]
        Of = full_op([(c, [(a, o) for a, o in ops_]) for c, ops_ in T if all(o in 'z+-' for _, o in ops_)])
        Os = dense(e.product_operator(T))
        Od = dense(e.product_operator(dagger(T)))
        assert np.max(np.abs(Od-Os.conj().T)) < 1e-12, (name, oname, 'dagger')
        words = {'O': (Os, Of), 'O O+': (Os @ Os.conj().T, Of @ Of.conj().T), 'H O': (Hs @ Os, Hf @ Of),
                 'H O H O+': (Hs @ Os @ Hs @ Os.conj().T, Hf @ Of @ Hf @ Of.conj().T), 'O O H': (Os @ Os @ Hs, Of @ Of @ Hf)}
        ok = []
        for P in (Ppos, Pneg):
            err = max(abs(np.trace(ws)-np.trace(P @ wf)) for ws, wf in words.values())
            scale = max(1.0, max(abs(np.trace(ws)) for ws, _ in words.values()))
            ok.append(err < 1e-10*scale)
        assert any(ok), (name, oname, [(k, np.trace(ws), np.trace(Ppos @ wf), np.trace(Pneg @ wf)) for k, (ws, wf) in words.items()])
        assert np.linalg.norm(Os) > 1e-6, (name, oname, 'zero operator')
        # accumulate
        x = xp.asarray(rng.normal(size=e.dim).astype(dt)); y0 = xp.asarray(rng.normal(size=e.dim).astype(dt)); y = y0.copy()
        e.product_operator(T)(x, y, accumulate=True)
        ref = (y0.get() if DEV == 'gpu' else y0) + Os @ (x.get() if DEV == 'gpu' else x)
        assert np.max(np.abs((y.get() if DEV == 'gpu' else y)-ref)) < 1e-12
        checked += 1
        print(f"{name}: {oname}: dim {e.dim}, {e.product_terms} terms, |O| {np.linalg.norm(Os):.4f}, words and adjoint agree")
assert checked == 12
print('test_product_operator: all checks passed')
