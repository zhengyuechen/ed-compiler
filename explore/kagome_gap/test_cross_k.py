#!/usr/bin/env python3
"""cross_k.py against the same numbers computed from the vectors on the spins (host engine, small cylinders).

    test_cross_k.py [ENGINE_DIR]

YC8 with two rings (20 spins) and YC4 with four rings (22 spins), S_z = 0.  For each: the lowest states of momentum 0
and c/2 from the layer DMRG (the YC4 one at a truncating bond dimension: the test compares two ways of contracting the
SAME matrix-product states, they need not be eigenstates), written as vectors (edc_dmrg_vector.to_vector); then
<K=0| D_{c/2}(class) |K=c/2> and <state| D_0(class) |state> for every class of bonds, from the block tensors
(cross_k) and from the vectors with S_i.S_j written on the spins.  Also: the classes of D_0 sum to the energy, the
overlap of a state with itself is 1, and S^z S^z times 3 against the full S.S (equal only between exact singlets)."""
import sys, os
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); V = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', '..'); sys.path.insert(0, here)
import cross_k as ck
ed, _ = ck._setup(V)
import edc_dmrg_vector as vec


def bond_on_vector(codes, v, i, j):
    bi, bj = (codes >> i) & 1, (codes >> j) & 1; out = np.where(bi == bj, 0.25, -0.25)*v
    sel = np.nonzero(bi != bj)[0]; out[np.searchsorted(codes, codes[sel] ^ ((1 << i) | (1 << j)))] += 0.5*v[sel]
    return out


def direct(lat, codes, va, vb, p):
    """{(layer, class): <va| sum_t exp(2 pi i p t / c) S.S |vb>} with the classes of cross_k."""
    md = ed.Model(lat); c = lat.c; out = {}
    for r in range(md.n):
        kd = md.kinds[md.site_kind[r]]; o = int(lat.offset[r])
        for name, bonds in ck.classes_intra(kd).items():
            out[(r, name)] = sum(np.exp(2j*np.pi*p*t/c)*np.vdot(va, bond_on_vector(codes, vb, o+a, o+b)) for t, a, b in bonds)
        if r+1 < md.n:
            o2 = int(lat.offset[r+1])
            for name, bonds in ck.classes_inter(lat, r).items():
                out[(r, name)] = sum(np.exp(2j*np.pi*p*t/c)*np.vdot(va, bond_on_vector(codes, vb, o+a, o2+b)) for t, a, b in bonds)
    return out


worst = 0.0
for c, Lx, D in ((4, 2, 256), (2, 4, 96)):
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; nup = N//2; codes = vec.sector_states(N, nup)
    E0, e0, _ = ed.ground_state(model, D, nup=nup, K=0, seed=0); E2, e2, _ = ed.ground_state(model, D, nup=nup, K=c//2, seed=0)
    v0, v2 = vec.to_vector(e0), vec.to_vector(e2); A = ck.State(ed, model, e0); B = ck.State(ed, model, e2)
    print(f'{lat.name}, {N} spins, D = {D}: E(K=0) = {E0:.10f}, E(K={c//2}) = {E2:.10f}; bond sizes {max(e0.bond_sizes())}, {max(e2.bond_sizes())}')
    pr = ck.Pair(A, B); vals = ck.measure(pr, c//2, 'all', log=lambda s: None); ref = direct(lat, codes, v0, v2, c//2); dmax = 0.0
    for o in vals:
        x = o['re'] + 1j*o['im']; y = ref[(o['layer'], o['cls'])]; dmax = max(dmax, abs(x-y))
        print(f'   layer {o["layer"]} {o["kind"]:4s} {o["cls"]:2s}: blocks {x.real:+.10f}{x.imag:+.10f}i   vectors {y.real:+.10f}{y.imag:+.10f}i')
    print(f'   staggered sums between the two momenta: largest difference {dmax:.1e}'); worst = max(worst, dmax); assert dmax < 1e-9
    zz = ck.measure(pr, c//2, 'zz', log=lambda s: None); dz = max(abs((a['re']+1j*a['im'])-(b['re']+1j*b['im'])) for a, b in zip(vals, zz))
    print(f'   3 x (S^z S^z part) against the full S.S: largest difference {dz:.1e} (zero only between exact singlets)')
    for X, v, E in ((A, v0, E0), (B, v2, E2)):
        pr = ck.Pair(X, X); vals = ck.measure(pr, 0, 'all', log=lambda s: None); ref = direct(lat, codes, v, v, 0)
        dmax = max(abs(o['re'] + 1j*o['im'] - ref[(o['layer'], o['cls'])]) for o in vals); tot = sum(o['re'] for o in vals)
        print(f'   summed bond energies of the classes: largest difference {dmax:.1e}; their sum {tot:.10f}, energy {E:.10f}; <state|state> = {pr.value:.12f}')
        worst = max(worst, dmax); assert dmax < 1e-9 and abs(tot-E) < 1e-8 and abs(pr.value-1) < 1e-10
print(f'cross_k agrees with the vectors on the spins: largest difference {worst:.1e}')


# ---- the reflection P of the cylinder applied to block tensors (reflect_state), and the doublet it forces at momentum pi
import reflect_state as rs


def reflect_vector(lat, codes, v):
    """P on a vector over the S_z sector: spin a of layer l goes to spin lat.P[l][a]."""
    img = [int(lat.offset[l]+lat.P[l][a]) for l in range(len(lat.layers)) for a in range(len(lat.layers[l]))]; t = np.zeros(len(codes), dtype=np.int64)
    for a in range(lat.N):
        t |= ((codes >> a) & 1) << img[a]
    out = np.empty_like(v); out[np.searchsorted(codes, t)] = v
    return out


for c, Lx, D in ((4, 2, 256), (2, 4, 96), (2, 3, 128)):
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; nup = N//2; codes = vec.sector_states(N, nup); _, H = vec.sector_hamiltonian(lat, nup)
    for K in (0, c//2):
        E, eng, _ = ed.ground_state(model, D, nup=nup, K=K, seed=0); A = ck.State(ed, model, eng); B = rs.reflect(ed, model, A); v = vec.to_vector(A); vP = vec.to_vector(B)
        d1 = np.abs(vP - reflect_vector(lat, codes, v)).max(); d2 = np.abs(vP - v.conj()).max(); ov = ck.Pair(A, B).value; EP, res = vec.measure(vP, H)
        print(f'{lat.name}, K = {K}: P on the blocks against the site permutation {d1:.1e}, against the conjugate vector {d2:.1e}; <state|P state> = {ov:+.8f} '
              f'(vectors {np.vdot(v, vP).real:+.8f}); E = {E:.10f}, E of the image {EP:.10f}')
        assert d1 < 1e-10 and d2 < 1e-10 and abs(ov-np.vdot(v, vP).real) < 1e-10 and abs(E-EP) < 1e-9
        if Lx % 2 == 1 and K == c//2:                                 # odd number of rings, momentum pi: every level twice
            w, Vx, _, _ = vec.exact_states(lat, nup, K, k=6); pairs = [abs(w[i+1]-w[i]) for i in (0, 2, 4)]
            Vx = np.linalg.qr(Vx[:2].T)[0].T                           # the two Lanczos vectors of a degenerate level need not be orthogonal
            wt = sum(abs(np.vdot(Vx[i], vP))**2 for i in (0, 1)); wt0 = sum(abs(np.vdot(Vx[i], v))**2 for i in (0, 1))
            print(f'   exact levels of this sector: ' + ' '.join(f'{x:.10f}' for x in w) + f'; splittings inside the pairs {pairs[0]:.1e} {pairs[1]:.1e} {pairs[2]:.1e}')
            Pm = np.array([[np.vdot(Vx[i], reflect_vector(lat, codes, Vx[j])) for j in (0, 1)] for i in (0, 1)]); pe = np.linalg.eigvalsh((Pm+Pm.conj().T)/2)
            print(f'   weight on the lowest pair: state {wt0:.10f}, its image {wt:.10f}; P inside the exact pair has the eigenvalues {pe[0]:+.8f} {pe[1]:+.8f}')
            print(f'   (the DMRG state here is close to an eigenstate of P, overlap with its image {ov:+.6f}: the partner of a state is P applied to its end-exchanged image)')
            assert max(pairs) < 1e-9 and abs(wt-1) < 1e-6 and abs(wt0-1) < 1e-6 and abs(pe[0]+1) < 1e-8 and abs(pe[1]-1) < 1e-8
print('reflect_state agrees with the site permutation; the level at momentum pi on three rings is a pair')


# ---- scalar chirality of the triangles: block tensors against S_i.(S_j x S_k) written with S^x, S^y, S^z on the spins
def spin_ops(N):
    idx = np.arange(1 << N, dtype=np.int64)

    def sz(f, a):
        return np.where((idx >> a) & 1, 0.5, -0.5)*f

    def sp(f, a):
        out = np.zeros_like(f); cl = ((idx >> a) & 1) == 0; out[idx[cl] | (1 << a)] = f[cl]; return out

    def sm(f, a):
        out = np.zeros_like(f); st_ = ((idx >> a) & 1) == 1; out[idx[st_] ^ (1 << a)] = f[st_]; return out
    sx = lambda f, a: 0.5*(sp(f, a)+sm(f, a)); sy = lambda f, a: (sp(f, a)-sm(f, a))/2j
    return dict(x=sx, y=sy, z=sz)


def chi_on_vector(ops, f, i, j, k):
    out = np.zeros_like(f)
    for (a, b, g), sg in ((('x', 'y', 'z'), 1), (('y', 'z', 'x'), 1), (('z', 'x', 'y'), 1), (('x', 'z', 'y'), -1), (('z', 'y', 'x'), -1), (('y', 'x', 'z'), -1)):
        out += sg*ops[a](ops[b](ops[g](f, k), j), i)
    return out


for c, Lx, D in ((4, 2, 256), (2, 3, 128)):
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; nup = N//2; codes = vec.sector_states(N, nup); ops = spin_ops(N)
    E0, e0, _ = ed.ground_state(model, D, nup=nup, K=0, seed=0); E2, e2, _ = ed.ground_state(model, D, nup=nup, K=c//2, seed=0); rnd = ed.DMRG(model, nup, 0, D0=3, seed=5)
    S0, S2, Sr = (ck.State(ed, model, e) for e in (e0, e2, rnd)); full = lambda v: np.bincount(codes, weights=v.real, minlength=1 << N) + 1j*np.bincount(codes, weights=v.imag, minlength=1 << N)
    f0, f2, fr = (full(vec.to_vector(X)) for X in (S0, S2, Sr)); worst = 0.0
    for name, A, B, fa, fb, p in (('K=0 with K=c/2', S0, S2, f0, f2, c//2), ('a random state of real tensors with itself', Sr, Sr, fr, fr, 0), ('the K=0 state with itself', S0, S0, f0, f0, 0)):
        pr = ck.Pair(A, B); vals = ck.chirality(pr, p, 'all', log=lambda s: None); big = 0.0
        for o in vals:
            r = o['layer']; ring_left = len(lat.layers[r]) == 2*c; cl = ck.classes_inter(lat, r); lo = {t: (a, b) for t, a, b in cl['lo']}; hi = {t: (a, b) for t, a, b in cl['hi']}; ref = 0.0
            for t in range(c):
                i, j, k = (hi[t][0], lo[t][0], lo[t][1]) if ring_left else (lo[t][1], hi[t][1], lo[t][0])
                gi, gj, gk = ((int(lat.offset[r])+i, int(lat.offset[r])+j, int(lat.offset[r+1])+k) if ring_left else (int(lat.offset[r+1])+i, int(lat.offset[r+1])+j, int(lat.offset[r])+k))
                ref += np.exp(2j*np.pi*p*t/c)*np.vdot(fa, chi_on_vector(ops, fb, gi, gj, gk))
            worst = max(worst, abs(o['re']+1j*o['im']-ref)); big = max(big, abs(ref))
        print(f'{lat.name}, chirality, {name}: largest value {big:.6f}, largest difference blocks - vectors {worst:.1e}')
        assert worst < 1e-9
print('the chirality of cross_k agrees with S_i.(S_j x S_k) on the spins')


# ---- spin response: <triplet, S_z = 1| O |singlet> and the norms <singlet| O^dagger O |singlet>, O = spin flips of one layer
for c, Lx, D in ((4, 2, 256), (2, 3, 128)):
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; ops = spin_ops(N); idx = np.arange(1 << N, dtype=np.int64); worst = 0.0
    E0, e0, _ = ed.ground_state(model, D, nup=N//2, K=0, seed=0); S0 = ck.State(ed, model, e0); c0 = vec.sector_states(N, N//2); c1 = vec.sector_states(N, N//2+1)
    f0 = np.zeros(1 << N, complex); f0[c0] = vec.to_vector(S0)

    def raise_on(f, a):
        out = np.zeros_like(f); cl = ((idx >> a) & 1) == 0; out[idx[cl] | (1 << a)] = f[cl]; return out
    for K in range(c):
        E1, e1, _ = ed.ground_state(model, D, nup=N//2+1, K=K, seed=0); S1 = ck.State(ed, model, e1); f1 = np.zeros(1 << N, complex); f1[c1] = vec.to_vector(S1)
        vals = ck.spin_response(ck.Pair(S1, S0), log=lambda s: None); nrm = ck.spin_norms(ck.Pair(S0, S0), K, log=lambda s: None); tot = 0.0
        for r in range(model.n):
            kd = model.kinds[model.site_kind[r]]; o = int(lat.offset[r]); subs = sorted(set(kd.sub)); vecs = {}
            for sb in subs:
                vecs[sb] = sum((np.exp(2j*np.pi*K*kd.cell[a]/c)/np.sqrt(c))*raise_on(f0, o+a) for a in range(kd.n) if kd.sub[a] == sb)
            comb = {'s': vecs[subs[0]]} if len(subs) == 1 else {'p': (vecs[subs[0]]+vecs[subs[1]])/np.sqrt(2), 'm': (vecs[subs[0]]-vecs[subs[1]])/np.sqrt(2)}
            for name, g in comb.items():
                x = next(q['re']+1j*q['im'] for q in vals if q['layer'] == r and q['cls'] == name); worst = max(worst, abs(x-np.vdot(f1, g))); tot += abs(x)**2
                for n2, g2 in comb.items():
                    y = next(q['re']+1j*q['im'] for q in nrm if q['layer'] == r and q['cls'] == name+n2); worst = max(worst, abs(y-np.vdot(g, g2)))
        print(f'{lat.name}, spin flips at momentum {K}: triplet {E1:.8f}, sum over layers and operators of |<T|O|S>|^2 = {tot:.6f}; largest difference blocks - vectors {worst:.1e}')
        assert worst < 1e-9
print('the spin response and the norms of cross_k agree with S^+ written on the spins')


# ---- excite_state: a spin flip on one layer applied to a saved state, as a state file of the new sector
import tempfile, excite_state as xs, edc_dmrg_state as st
for c, Lx, D in ((4, 2, 256), (2, 3, 128)):
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; idx = np.arange(1 << N, dtype=np.int64); worst = 0.0; wn = 0.0; wE = 0.0
    E0, e0, _ = ed.ground_state(model, D, nup=N//2, K=0, seed=0); d = tempfile.mkdtemp(prefix='edc_excite_'); f = os.path.join(d, 's.npz'); st.save_state(e0, f)
    S0 = ck.State(ed, model, f); c0 = vec.sector_states(N, N//2); c1, H1 = vec.sector_hamiltonian(lat, N//2+1); f0 = np.zeros(1 << N, complex); f0[c0] = vec.to_vector(S0)

    def raise_on(g, a):
        out = np.zeros_like(g); cl = ((idx >> a) & 1) == 0; out[idx[cl] | (1 << a)] = g[cl]; return out
    for x in range(model.n):
        kd = model.kinds[model.site_kind[x]]; o = int(lat.offset[x]); subs = sorted(set(kd.sub))
        for K in range(c):
            vecs = {sb: sum((np.exp(2j*np.pi*K*kd.cell[a]/c)/np.sqrt(c))*raise_on(f0, o+a) for a in range(kd.n) if kd.sub[a] == sb) for sb in subs}
            comb = {'s': vecs[subs[0]]} if len(subs) == 1 else {'p': (vecs[subs[0]]+vecs[subs[1]])/np.sqrt(2), 'm': (vecs[subs[0]]-vecs[subs[1]])/np.sqrt(2)}
            for op, g in comb.items():
                B, nrm = xs.excite(ed, model, S0, x, K, op); v = vec.to_vector(B); gn = np.linalg.norm(g); ref = g[c1]/gn
                worst = max(worst, abs(abs(np.vdot(ref, v))-1), abs(np.linalg.norm(v)-1)); wn = max(wn, abs(nrm-gn))
                if K == 1 and op != 'm':                                # the file, read back by the engine: canonical form and energy
                    path = os.path.join(d, f'x{x}.npz'); xs.save(B, path); eng = st.load_state(path, model); can = st.canonical(eng); Ee, nn, _ = st.energy(eng, eng.loaded['centre'])
                    wE = max(wE, abs(Ee - vec.measure(v, H1)[0]), abs(nn-1)); assert can['centre'] == x
    print(f'{lat.name}: spin flips on every layer, every momentum: 1 - |overlap with S^+ on the spins| {worst:.1e}, norm of O|state> {wn:.1e}; '
          f'file read back by the engine (centre on the layer): energy and norm {wE:.1e}')
    assert worst < 1e-9 and wn < 1e-9 and wE < 1e-8
print('excite_state agrees with S^+ written on the spins')
