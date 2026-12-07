#!/usr/bin/env python3
"""A (j, k) state of su2_far.py written as a state of the (S_z, k) layer engine (edc.dmrg.layer), and the half-period translation
along a2 measured on it.

Why.  Within one momentum sector K (along a1) the 48-site torus has several 2D momenta: K = 2 holds M and Lambda, K = 0 holds
{Gamma, M} and Sigma.  The translation by two rows, T2^2, has eigenvalue +1 on k2 in {0, 1/2} and -1 on k2 in {1/4, 3/4}, so its
expectation value tells which kind of level a state follows.  In fold order with L = 4 rows, T2^2 is the reversal of the layer
chain combined with a shift inside every layer -- the map edc.dmrg.mirror applies to (S_z, k) states.  So the (j, k) state is
written in the (S_z, k) basis and the frozen mirror tool does the rest.

Conversion (conventions of explore/dmrg/su2_dmrg.py).  Bond labels (2j, k) are of everything to the left; the state saved after a
sweep has its centre on layer 0 (C[a, s, b] in |((a s) j_b, b) 0>, a trivial) and right-canonical tensors B[b', s, b] with
b' = (s b) on the other layers; the right end carries a ghost multiplet of spin S (the chain with it is a singlet).  A right
multiplet b with S_z = m_b of the right part is the (S_z, k) bond state with S_z(left) = -m_b and the same k.  The physical state
with M = +S is the ghost component m_g = -S.  Every coupling becomes a Clebsch-Gordan coefficient (su2_layer.cg); the layer
multiplets become vectors in the real layer basis (su2_layer.LayerSU2.vec).  The projection on m_g breaks the right-canonical
form, which an RQ pass from the right end restores (no truncation).

    su2_to_u1.py check24            24-site torus (2,0),(0,4): a (j, k) state for S = 0 and S = 1 at K = 0 and K = 1, converted;
                                    energy against the (j, k) energy, <T2^2> against exact diagonalisation
    su2_to_u1.py state.pkl          a state saved by su2_far.py ladder ... save=: energy after conversion, <T2^2>
    su2_to_u1.py project a.pkl ...  also the weights and energies of the T2^2 = +1 and -1 parts (certificate-line tools)"""
import sys, os, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', '..', 'dmrg'), os.path.join(HERE, '..', '..', '..')):
    sys.path.insert(0, p)
import numpy as np
import edc.dmrg.layer as ed
import edc.dmrg.state as st
import edc.dmrg.mirror as mir
from edc.dmrg.excited import state_overlap
from su2_layer import cg
import su2_far as sf
from torus_layers import kagome_torus


def convert(S, lat, smodel=None):
    """S: dict with T (list of block dicts), Dims, labels, S2, K (su2_far.py ladder save=).  Returns a host ed.DMRG engine."""
    model = ed.Model(lat); smodel = smodel or sf.SU2ModelFar(lat); n = model.n; N = lat.N; S2, K = S['S2'], S['K']; mod = model.mod
    nleft = [int(x) for x in lat.offset]; T = S['T']; Dm = S['Dims']; labels = S['labels']
    eng = ed.DMRG(model, N//2 + S2//2, K)
    # bond states: (S_z, k) label of bond r <- (su2 label L, alpha, 2 m_b), ordered by L, then m, then alpha
    pos = [dict() for _ in range(n + 1)]
    for r in range(n + 1):
        counts = {}
        for L in sorted(labels[r]):
            d = Dm[r].get(L, 0)
            if not d:
                continue
            tms = [-S2] if r == n else range(-L[0], L[0] + 1, 2)
            for tm in tms:
                nup = nleft[r]//2 - tm//2; key = (nup, L[1] % mod); o = counts.get(key, 0); pos[r][(L, tm)] = (key, o); counts[key] = o + d
        b = eng.bond[r]; dims = np.zeros(b.n, dtype=np.int32)
        for (nup, k), cnt in counts.items():
            i = b.lookup(np.array([nup]), np.array([k]))[0]
            if i >= 0:                                                  # labels the target sector cannot reach carry no weight after the ghost projection
                dims[i] = cnt
        b.dims[:] = dims
        pos[r] = {key: (int(b.lookup(np.array([v[0][0]]), np.array([v[0][1]]))[0]), v[1]) for key, v in pos[r].items()}
        pos[r] = {key: v for key, v in pos[r].items() if v[0] >= 0}
    tensors = []; dropped = [0.0]
    for r in range(n):
        p = ed.Plan(model, r, eng.bond[r], eng.bond[r+1]); M = np.zeros(p.size); lay = smodel.lay[r]; kd = model.kinds[model.site_kind[r]]; nl = kd.n
        for (la, q, lb), X in T[r].items():
            X = np.asarray(X); Da, nq, Db = X.shape; js = q[0]
            ja, jb = la[0], lb[0]
            for tms in range(-js, js + 1, 2):
                blk = kd.blocks.get(((nl + tms)//2, q[1] % mod))
                if blk is None:
                    continue
                V = np.array([lay.vec[(i, tms)][blk] for i in lay.by[q]])          # (nq, block states)
                W = np.einsum('aub,us->asb', X, V)                                    # (Da, block states, Db)
                if r == 0:                                                           # centre, a trivial: s coupled with b to a singlet
                    pairs = [(tms, -tms, cg(jb, tms, jb, -tms, 0, 0))] if ja == 0 else []
                    pairs = [(0, tmb, c_) for (_, tmb, c_) in pairs]                 # left bond 0: the single state of label (0, 0)
                else:
                    pairs = []
                    for tmb in ([-S2] if r == n - 1 else range(-jb, jb + 1, 2)):
                        tmp = tms + tmb
                        if abs(tmp) <= ja:
                            c_ = cg(js, tms, jb, tmb, ja, tmp)
                            if c_:
                                pairs.append((tmp, tmb, c_))
                for tml, tmb, c_ in pairs:
                    if (la, tml) not in pos[r] or (lb, tmb) not in pos[r+1]:
                        dropped[0] += float(np.sum((c_*W)**2)); continue
                    i, o_l = pos[r][(la, tml)]                                  # r = 0: la = (0, 0), tml = 0
                    j, o_r = pos[r+1][(lb, tmb)]
                    Ci = int(p.C[i]); Mi = M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), Ci)
                    assert all(int(p.mr[i, s]) == j for s in blk), 'label bookkeeping'
                    cols = (p.cst[i, blk][:, None] + o_r + np.arange(Db)[None, :]).ravel()
                    Mi[np.ix_(o_l + np.arange(Da), cols)] += c_*W.reshape(Da, -1)
        tensors.append(M)
    # restore the right-canonical form from the right end (the ghost projection broke it), then normalise the centre.  Near the
    # right end the projection leaves fewer states than the multiplet count (a bond label with more rows than its block has
    # columns), so the pass works on blocks and lets every bond dimension drop to the rank its block allows (no truncation).
    blocks = []
    for r in range(n):
        p = ed.Plan(model, r, eng.bond[r], eng.bond[r+1]); M = tensors[r]; d = {}
        for i in np.nonzero(p.DL)[0]:
            Mi = M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i]))
            for s in np.nonzero(p.cw[i])[0]:
                d[(int(i), int(s))] = (int(p.mr[i, s]), Mi[:, int(p.cst[i, s]):int(p.cst[i, s]) + int(p.cw[i, s])].copy())
        blocks.append(d)
    for r in range(n - 1, 0, -1):
        rows = {}
        for (i, s), (j, X) in blocks[r].items():
            rows.setdefault(i, []).append(s)
        dims = eng.bond[r].dims
        for i, ss in rows.items():
            A = np.hstack([blocks[r][(i, s)][1] for s in ss])
            Q, R = np.linalg.qr(A.T)                                                 # A = R^T Q^T, R: (k, D_old)
            k_ = Q.shape[1]; o = 0
            for s in ss:
                j, X = blocks[r][(i, s)]; w = X.shape[1]; blocks[r][(i, s)] = (j, np.ascontiguousarray(Q.T[:, o:o + w])); o += w
            for key, (j, B) in blocks[r-1].items():
                if j == i:
                    blocks[r-1][key] = (j, B @ R.T)
            dims[i] = k_
    for r in range(n):                                                               # flat tensors in the layout of the new dimensions
        p = ed.Plan(model, r, eng.bond[r], eng.bond[r+1]); M = np.zeros(p.size)
        for (i, s), (j, X) in blocks[r].items():
            if p.DL[i] and p.cw[i, s]:
                assert X.shape == (int(p.DL[i]), int(p.cw[i, s])) and int(p.mr[i, s]) == j, 'layout after the pass'
                M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i]))[:, int(p.cst[i, s]):int(p.cst[i, s]) + X.shape[1]] = X
        tensors[r] = M
    tensors[0] /= np.linalg.norm(tensors[0])
    st.install(eng, [b.dims.copy() for b in eng.bond], tensors, 0, True); eng.dropped_weight = dropped[0]
    return eng, model


def _rank(L):
    return [v for k in range(L) for v in (k, 2*L - 1 - k)]


def perm_u(model, lat, c, L):
    """Site map of P_u (chain reversal with the uniform shift +1 inside every layer), in the global numbering."""
    n = model.n; rank = _rank(L); where = {l: i for i, l in enumerate(rank)}; off = lat.offset; idx = {}
    for i_, ys in enumerate(lat.layers):
        for a, y in enumerate(ys):
            idx[(i_, y)] = int(off[i_] + a)
    perm = []
    for i_, ys in enumerate(lat.layers):
        i2 = where[(rank[i_] + 4) % (2*L)]; assert i2 == n - 1 - i_
        perm += [idx[(i2, (y + 1) % c)] for y in ys]
    return perm


def q_signed(eng, model, c, L, t):
    """A host engine holding Q|psi>: sign (-1)^k on the layer states of the wrapped layers (rows L-2, L-1) when the wrap shift
    d = -(t + L/2) mod c is c/2; Q = 1 when d = 0.  Same centre as eng; Q is diagonal per layer, so the canonical form is kept."""
    n = model.n; rank = _rank(L); d = (-(t + L//2)) % c; assert (2*d) % c == 0, 'the wrap shift is not a real phase'
    tensors = [np.asarray(st._host(eng.M[l]), dtype=np.float64).copy() for l in range(n)]
    if d:
        for l in range(n):
            if rank[l] < 2*L - 4:
                continue
            p = eng.plan[l]; kd = model.kinds[model.site_kind[l]]; sg = np.where(kd.sk % 2, -1.0, 1.0)
            for i in np.nonzero(p.DL)[0]:
                Mi = tensors[l][int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i]))
                for s in np.nonzero(p.cw[i])[0]:
                    Mi[:, int(p.cst[i, s]):int(p.cst[i, s]) + int(p.cw[i, s])] *= sg[s]
    nup, K = int(eng.bond[n].m[0]), int(eng.bond[n].k[0]); centre = st.canonical(eng)['centre']; assert centre is not None
    eq = ed.DMRG(model, nup, K); st.install(eq, [b.dims.copy() for b in eng.bond], tensors, centre, False)
    return eq, d


def mirror_u(eng, model, perm):
    """The frozen mirror tool with its end exchange replaced by the map perm (P_u): P_u |psi> = exp(-i pi 2 K / c) |mirror(psi)>."""
    from fractions import Fraction
    orig = mir.end_exchange; mir.end_exchange = lambda lat_: (Fraction(1), perm)
    try:
        return mir.mirror(eng, model)
    finally:
        mir.end_exchange = orig


def t_image(eng, model, lat, c, L, t):
    """(G, phi, d) with T2^2 |psi> = phi |G>, G an engine; phi = exp(-i pi 2 K / c) (real for the tori used here)."""
    assert L == 4, 'T2^2 is the chain reversal only for 4 rows'
    eq, d = q_signed(eng, model, c, L, t); G = mirror_u(eq, model, perm_u(model, lat, c, L))
    K = int(eng.bond[model.n].k[0]); phi = np.exp(-1j*np.pi*2*K/c); assert abs(phi.imag) < 1e-12
    return G, float(phi.real), d


def half_translation(eng, model, lat, c, L, t=0):
    """<T2^2> (translation by two rows along a2) of the state of eng, L = 4 rows in fold order.

    T2^2 moves cylinder layer l to l + 4 (mod 8) = the reversal of the chain.  Inside a layer it moves the position by +1 when the
    row does not wrap and by 1 - (t + L/2) when it does ((x, y + L) ~ (x - t, y)).  So T2^2 = P_u Q: Q translates the wrapped
    layers (rows L-2, L-1) by d = -(t + L/2) positions, which on a layer state of momentum label k is the phase exp(-2 pi i k d / c)
    -- real (+-1) when 2 d = 0 mod c, the case of 24 = (2,4,0) and 48 = (4,4,0) -- and P_u is the chain reversal with the
    uniform shift +1, applied by the frozen mirror tool (its end_exchange is replaced here by that map; the tool itself does not
    need the map to be a symmetry of H, only to keep the labels).  Mirror convention: P_u |psi> = exp(-i pi t' K / c) |mirror(psi)>
    with t' = 2 x shift = 2."""
    G, phi, d = t_image(eng, model, lat, c, L, t); ov = state_overlap(eng, G)
    return complex(phi*ov), dict(wrap_shift=d, overlap=ov)


def projected(eng, model, lat, c, L, t, device='cpu'):
    """Weights and energies of the two T2^2 classes, with the certificate line's tools (gapcert/torus_ident.py, explore/kagome_gap/cross_k.py;
    imported read-only): E_pm = (E +- <H T>)/(1 +- <T>), each an upper bound for the lowest level of its class in this (S, K) sector.
    Its <T> is an independent implementation of T2^2 (per-layer maps from the cell coordinates), so it also checks half_translation."""
    root = os.path.join(HERE, '..', '..', '..'); saved = sys.argv
    sys.argv = [saved[0], root, os.path.join(HERE, '..'), HERE]
    try:
        import torus_ident as ti
    finally:
        sys.argv = saved
    cd = ti.coords(lat, c, L, t); maps = ti.half_shift_maps(model, cd, c, L, t, model.mod)
    if device != 'gpu':
        return ti.projected_energies(ti.ck.State(ed, model, eng), model, maps)
    import pair_gpu                                                    # same loops, block products on the GPU, byte-bounded cache
    base = ti.ck.Pair; G = pair_gpu.make(base); ti.ck.Pair = G
    try:
        return ti.projected_energies(ti.ck.State(ed, model, eng), model, maps)
    finally:
        ti.ck.Pair = base; G.reset()


if __name__ == '__main__':
    if sys.argv[1] == 'check24':
        lat = kagome_torus(2, 4, ed=ed); smodel = sf.SU2ModelFar(lat)
        for S2, K in ((0, 0), (0, 1), (2, 0), (2, 1)):
            E, eng2, rows, _ = sf.run(lat, 300, S2, K, sweeps=6, extra=4, log=lambda s: None)
            S = dict(T=eng2.T, Dims=eng2.D, labels=eng2.labels, S2=S2, K=K)
            eng, model = convert(S, lat, smodel); Eu = st.energy(eng, 0)[0]
            val, info = half_translation(eng, model, lat, 2, 4, 0)
            print(f'24 sites, S = {S2//2}, K = {K}: (j, k) energy {E:.10f}, after conversion {Eu:.10f} (difference {Eu-E:+.1e}); <T2^2> = {val.real:+.6f}{val.imag:+.1e}i ({info})', flush=True)
        sys.exit()
    proj = sys.argv[1] == 'project'; kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a); dev = kw.get('device', 'cpu')
    files = [a for a in (sys.argv[2:] if proj else sys.argv[1:]) if '=' not in a]
    if dev == 'gpu':
        import cupy as cp, pair_gpu; pair_gpu.track()
    if proj:
        sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'gapcert'))
    for path in files:
        S = pickle.load(open(path, 'rb')); lat = kagome_torus(S['c'], S['L'], S['t'], ed=ed); t0 = time.time()
        eng, model = convert(S, lat); Eu = st.energy(eng, 0)[0]
        val, info = half_translation(eng, model, lat, S['c'], S['L'], S['t'])
        print(f'{os.path.basename(path)}: (j, k) energy {S["E"]:.10f}, after conversion {Eu:.10f} (difference {Eu - S["E"]:+.1e}); <T2^2> = {val.real:+.6f}{val.imag:+.1e}i ({info}); {time.time()-t0:.0f} s', flush=True)
        if proj:
            t1 = time.time(); P = projected(eng, model, lat, S['c'], S['L'], S['t'], device=dev)
            print(f'    projected (certificate-line tools): <T> = {P["T"][0]:+.6f}, weight T=+1 {P["w_plus"]:.6f} with energy {P["E_plus"]:.8f}, '
                  f'weight T=-1 {P["w_minus"]:.6f} with energy {P["E_minus"]:.8f}; E {P["E"]:.10f}, reconstructed {P["reconstructed"]:.10f}; {time.time()-t1:.0f} s'
                  + (f'; device {dev}, peak in use {pair_gpu.peak_used()/2**30:.2f} GiB, pool reserved {cp.get_default_memory_pool().total_bytes()/2**30:.2f} GiB' if dev == 'gpu' else ''), flush=True)
            print(f'    full precision: w+ {P["w_plus"]!r} E+ {P["E_plus"]!r} w- {P["w_minus"]!r} E- {P["E_minus"]!r} HT {P["HT"]!r}', flush=True)
