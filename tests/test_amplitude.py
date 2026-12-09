#!/usr/bin/env python3
"""edc.ed.amplitude checked against an independent route: the block's lowest state from a symmetrised basis and a
Hamiltonian built here in the S_z = 0 space, orbit stabilisers counted here, the star found here from Cartesian
positions and its RDM from a full-space partial trace.  The block itself (site permutations and characters) is taken from
LatticeCluster.group and only checked to be a group of lattice automorphisms with a 1D real character.
Needs the compiled engine (CPU; the device test needs a GPU and CuPy); run from the repository root with PYTHONPATH=src:.
on a compute node."""
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (ROOT, os.path.join(ROOT, 'src')):
    if d not in sys.path:
        sys.path.insert(0, d)

import edc.ed.amplitude as am                                               # noqa: E402
from edc.lattice.clusters import LatticeCluster                             # noqa: E402

T12 = ((2, 0), (0, 2)); T18 = ((2, -2), (-2, -1)); T24 = ((1, 2), (-3, 2))


# ---------------------------------------------------------------------------------------------------------------------
# reference constructions (no edc.ed.amplitude code)
def sz0_codes(N):
    a = np.arange(1 << N, dtype=np.int64); return a[np.bitwise_count(a) == N//2]


def permute(codes, perm):
    """Bit t of each code moves to bit perm[t]."""
    out = np.zeros_like(codes)
    for t, q in enumerate(perm):
        out |= ((codes >> t) & 1) << int(q)
    return out


def block_group(cl, k, irrep, flip):
    """(images of every S_z = 0 code under every element, characters) with the spin flip folded in; checks that the
    permutations are bond automorphisms, closed, and that the characters are a real 1D representation."""
    perms, chars, _ = cl.group(k, irrep); chars = np.array(chars)
    assert np.abs(chars.imag).max() < 1e-12; chars = chars.real
    bonds = {tuple(sorted(b)) for b in cl.bonds(1)}; assert len(bonds) == 2*cl.N
    key = {tuple(p): i for i, p in enumerate(perms)}
    for p in perms:
        assert {tuple(sorted((p[a], p[b]))) for a, b in bonds} == bonds
    for i, p in enumerate(perms):                                              # closure and chi(p q) = chi(p) chi(q)
        for j, q in enumerate(perms):
            pq = tuple(p[q[t]] for t in range(cl.N)); assert pq in key
            assert abs(chars[key[pq]] - chars[i]*chars[j]) < 1e-12
    codes = sz0_codes(cl.N); full = (1 << cl.N) - 1; imgs, ch = [], []
    for p, c in zip(perms, chars):
        im = permute(codes, p); imgs.append(im); ch.append(c)
        if flip:
            imgs.append(im ^ full); ch.append(c*flip)
    return codes, np.array(imgs), np.array(ch)


def h_apply(N, bonds, codes, X):
    """sum_<ij> S_i.S_j on the columns of X (rows = codes, all S_z = 0 codes in increasing order)."""
    X = X.reshape(len(codes), -1); Y = np.zeros_like(X)
    for i, j in bonds:
        d = ((codes >> i) & 1) != ((codes >> j) & 1)
        Y += np.where(d, -0.25, 0.25)[:, None]*X
        src = np.searchsorted(codes, codes[d] ^ ((1 << i) | (1 << j))); Y[d] += 0.5*X[src]
    return Y


def reference_block(cl, k, irrep, flip):
    """Orthonormal symmetrised basis B (rows = S_z = 0 codes) of the block and its spectrum."""
    codes, imgs, ch = block_group(cl, k, irrep, flip); n = len(codes)
    rep = imgs.min(axis=0); reps = np.unique(rep); col = np.searchsorted(reps, rep)
    B = np.zeros((n, len(reps)))
    for g in range(len(ch)):                                                   # column of r: sum_g chi(g) |g r> (any convention: real chi)
        np.add.at(B, (np.searchsorted(codes, imgs[g]), col), ch[g]*(codes == rep))
    nrm = np.linalg.norm(B, axis=0); B = B[:, nrm > 1e-9]/nrm[nrm > 1e-9]
    assert np.abs(B.T @ B - np.eye(B.shape[1])).max() < 1e-12
    Hb = B.T @ h_apply(cl.N, cl.bonds(1), codes, B); w, v = np.linalg.eigh((Hb + Hb.T)/2)
    return codes, B, w, v


def own_star(cl):
    """Torus sites at the 12 star positions about the origin (hexagon sites at 60k degrees radius 1/2, tips at 60k + 30
    radius sqrt 3/2), from the Cartesian positions modulo the torus vectors."""
    u = lambda deg: np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    want = [0.5*u(60*k) for k in range(6)] + [math.sqrt(3)/2*u(60*k + 30) for k in range(6)]
    T = cl.cart @ cl.M.astype(float); pos = np.array([cl.cartesian(t) for t in range(cl.N)]); out = []
    for r in want:
        f = np.linalg.solve(T, (pos - r).T).T; hit = np.nonzero(np.abs(f - np.round(f)).max(axis=1) < 1e-9)[0]
        assert len(hit) == 1, (r, hit); out.append(int(hit[0]))
    return out


def full_amplitudes(S):
    codes = sz0_codes(S.N); a = S.amplitudes(codes); a = a.get() if hasattr(a, 'get') else np.asarray(a)
    return codes, a


def host(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def real_blocks(cl):
    """Non-Gamma momenta with real characters (2k = 0 mod 2 pi) and their real irreps."""
    out = []
    for k in cl.momenta():
        if max(abs(k[0]), abs(k[1])) < 1e-9 or any(abs(2*v/(2*math.pi) - round(2*v/(2*math.pi))) > 1e-9 for v in k):
            continue
        for name, chi in cl.irrep_table(k).items():
            if all(abs(complex(c).imag) < 1e-12 for c in chi.values()):
                out.append((k, name))
    return out


def sector_text(k, irrep, flip):
    return f'{k[0]/math.pi:.12g},{k[1]/math.pi:.12g},{irrep},{flip}'


# ---------------------------------------------------------------------------------------------------------------------
def _compare_block(vec, sector, k, irrep, flip, label):
    cl = LatticeCluster('kagome', *vec)
    codes, B, w, v = reference_block(cl, k, irrep, flip)
    assert B.shape[1] > 0, f'{label}: empty block'
    S = am.SectorState(*vec, sector, device='cpu'); c2, psi = full_amplitudes(S)
    assert np.array_equal(c2, codes) and S.dim == B.shape[1], (S.dim, B.shape[1])
    assert abs(S.E - w[0]) < 1e-9, (S.E, w[0])
    assert abs(psi @ psi - 1) < 1e-12, psi @ psi
    lev = np.nonzero(np.abs(w - w[0]) < 1e-8)[0]; ref = B @ v[:, lev]
    if len(lev) == 1:
        s = np.sign(ref[:, 0] @ psi); err = float(np.abs(psi - s*ref[:, 0]).max())
    else:                                                                       # degenerate in the block: psi inside the level
        err = float(np.abs(ref @ (ref.T @ psi) - psi).max())
    assert err < 1e-8, (label, err)
    r = h_apply(cl.N, cl.bonds(1), codes, psi)[:, 0] - S.E*psi; assert np.linalg.norm(r) < 1e-8
    _, imgs, ch = block_group(cl, k, irrep, flip)                              # psi(g sigma) = chi(g) psi(sigma), every g
    sym = max(float(np.abs(psi[np.searchsorted(codes, imgs[g])] - ch[g]*psi).max()) for g in range(len(ch)))
    assert sym < 1e-12, sym
    bad = np.array([0, (1 << (cl.N//2 + 1)) - 1, 1], dtype=np.uint64)          # wrong popcount: zero
    assert np.abs(host(S.amplitudes(bad))).max() == 0
    print(f'  {label}: dim {S.dim}, E {S.E:.12f} (own {w[0]:.12f}, level {len(lev)}), max |psi - own| {err:.1e}, symmetry {sym:.1e}')
    return S, codes, psi


def test_full_space_12_gamma():
    _compare_block(T12, 'gamma', (0.0, 0.0), 'X0', 1, '12 Gamma X0 +1')


def test_full_space_12_nongamma():
    cl = LatticeCluster('kagome', *T12); done = 0
    for k, ir in real_blocks(cl)[:2]:
        for fl in (1, -1):
            if reference_block(cl, k, ir, fl)[1].shape[1] == 0:
                continue
            _compare_block(T12, sector_text(k, ir, fl), k, ir, fl, f'12 k/pi=({k[0]/math.pi:g},{k[1]/math.pi:g}) {ir} {fl:+d}'); done += 1
    assert done >= 2


def test_full_space_18():
    _compare_block(T18, 'gamma', (0.0, 0.0), 'X0', 1, '18 Gamma X0 +1')
    cl = LatticeCluster('kagome', *T18); blocks = real_blocks(cl); assert blocks, 'no real non-Gamma block on 18'
    for k, ir in blocks:
        for fl in (1, -1):
            if reference_block(cl, k, ir, fl)[1].shape[1]:
                _compare_block(T18, sector_text(k, ir, fl), k, ir, fl, f'18 k/pi=({k[0]/math.pi:g},{k[1]/math.pi:g}) {ir} {fl:+d}')
                return
    raise AssertionError('no non-empty real non-Gamma block on 18')


def test_representatives():
    for vec, sector, k, ir, fl in ((T12, 'gamma', (0.0, 0.0), 'X0', 1), (T18, 'gamma', (0.0, 0.0), 'X0', 1)):
        cl = LatticeCluster('kagome', *vec); S = am.SectorState(*vec, sector, device='cpu')
        reps, amp, stab = (host(x) for x in S.representatives())
        assert len(reps) == S.dim and len(np.unique(reps)) == S.dim
        G = S.G; norm = float(np.sum(G/stab*amp*amp)); assert abs(norm - 1) < 1e-12, norm
        codes, imgs, ch = block_group(cl, k, ir, fl); assert imgs.shape[0] == G
        idx = np.searchsorted(codes, reps.astype(np.int64)); assert np.array_equal(codes[idx], reps.astype(np.int64))
        own = (imgs[:, idx] == codes[idx][None, :]).sum(axis=0)
        assert np.array_equal(own, stab.astype(np.int64)), (own[:10], stab[:10])
        assert len(np.unique(imgs[:, idx].min(axis=0))) == S.dim                # one representative per orbit
        assert np.abs(host(S.amplitudes(reps)) - amp).max() < 1e-15
        print(f'  representatives {cl.N}: {S.dim} rows, |G| {G}, sum |G|/|Stab| psi^2 = {norm:.15f}')


def test_star_rdm_24():
    import edc.ed.star as es
    cl = LatticeCluster('kagome', *T24); star = own_star(cl)
    S = am.SectorState(*T24, 'gamma', device='cpu'); assert S.star == star, (S.star, star)
    bonds = {tuple(sorted(b)) for b in cl.bonds(1)}; _, sb = es.star()
    img = {tuple(sorted((star[i], star[j]))) for i, j in sb}; inside = {b for b in bonds if b[0] in star and b[1] in star}
    ext = {b for a, b in list(bonds) + [(j, i) for i, j in bonds] if a in star and b not in star}
    print(f'  24 star: {star}, bonds present {img <= bonds}, extra {len(inside - img)}, external neighbours {len(ext)}')
    codes, psi = full_amplitudes(S); N = S.N
    r = h_apply(N, cl.bonds(1), codes, psi)[:, 0] - S.E*psi; assert np.linalg.norm(r) < 1e-8, np.linalg.norm(r)
    f = np.zeros(1 << N); f[codes] = psi; rest = [t for t in range(N) if t not in star]
    M = f.reshape((2,)*N).transpose([N - 1 - t for t in star] + [N - 1 - t for t in rest]).reshape(1 << 12, -1); ref = M @ M.T
    t0 = time.time(); rho = S.star_rdm(); dt = time.time() - t0
    a = np.arange(1 << 12); pc = np.bitwise_count(a); worst = 0.0
    for p in range(13):
        sel = a[pc == p]; R = rho[p]; worst = max(worst, float(np.abs(R - ref[np.ix_(sel, sel)]).max()))
    assert worst < 1e-12, worst
    assert abs(sum(np.trace(R) for R in rho.values()) - 1) < 1e-12
    small = S.star_rdm(chunk_bytes=1 << 20)                                     # many chunks: same result
    assert max(float(np.abs(small[p] - rho[p]).max()) for p in rho) < 1e-14
    print(f'  24 Gamma: E {S.E:.12f}, star_rdm {dt:.1f} s, max |rho - own| {worst:.1e}')


def test_checks_small():
    for vec, sector in ((T12, 'gamma'), (T18, 'gamma')):
        S = am.SectorState(*vec, sector, device='cpu'); c = S.checks()
        print(f'  checks {S.N}: {c}')
        assert abs(c['full_space_norm'] - 1) < 1e-12 and c['symmetry_max_abs'] < 1e-12 and c['spin_flip_max_abs'] < 1e-12
        assert c['residual_rms_over_amplitude_rms'] < 1e-8
    cl = LatticeCluster('kagome', *T12); k, ir = real_blocks(cl)[0]
    for fl in (1, -1):
        if reference_block(cl, k, ir, fl)[1].shape[1]:
            c = am.SectorState(*T12, sector_text(k, ir, fl), device='cpu').checks(); print(f'  checks 12 {sector_text(k, ir, fl)}: {c}')
            assert abs(c['full_space_norm'] - 1) < 1e-12 and c['symmetry_max_abs'] < 1e-12 and c['spin_flip_max_abs'] < 1e-12
            break


def test_cpu_gpu_same():
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception as e:
        raise RuntimeError(f'no GPU here: {e}')
    for vec, sector in ((T18, 'gamma'), (T24, 'gamma')):
        a = am.SectorState(*vec, sector, device='cpu'); b = am.SectorState(*vec, sector, device='gpu')
        codes = sz0_codes(a.N); pa = host(a.amplitudes(codes)); pb = host(b.amplitudes(cp.asarray(codes)))
        s = np.sign(pa @ pb); err = float(np.abs(pa - s*pb).max()); assert err < 1e-9, err
        ra, rb = host(a.representatives()[0]), host(b.representatives()[0]); assert np.array_equal(ra, rb)
        sa, sb = host(a.representatives()[2]), host(b.representatives()[2]); assert np.array_equal(sa, sb)
        print(f'  cpu vs gpu {a.N}: E {a.E:.12f} / {b.E:.12f}, max |psi_cpu - (+-)psi_gpu| {err:.1e}')
    ra, rb = a.star_rdm(), b.star_rdm()
    print(f'  cpu vs gpu star_rdm 24: {max(float(np.abs(ra[p] - rb[p]).max()) for p in ra):.1e}')
    assert max(float(np.abs(ra[p] - rb[p]).max()) for p in ra) < 1e-12


# ---------------------------------------------------------------------------------------------------------------------
# changes of 2026-12-09 (E-series): stored connectivity, from_export, guards
_FLIP_MINUS = {}


def flip_minus_sector(vec):
    """A non-empty block with spin flip -1 and real characters, non-Gamma when there is one (sector text, k, irrep).  Only
    chooses the block: its dimension from the engine's tables (no dense reference basis, which needs ~300 GB at 24 sites)."""
    if vec not in _FLIP_MINUS:
        cl = LatticeCluster('kagome', *vec)
        for k, ir in real_blocks(cl) + [((0.0, 0.0), 'X0')]:
            e = am.edc_sub.SubEngine(cl.heisenberg(1.0), cl.N//2, cl, k, ir, -1, device='cpu', store_states=False, stored=False)
            if e.dim:
                _FLIP_MINUS[vec] = (sector_text(k, ir, -1), k, ir); break
        else:
            raise AssertionError(f'no flip -1 real block on {vec}')
    return _FLIP_MINUS[vec]


def test_stored_lanczos():
    """stored=True (default) and stored=False: the same energy, and amplitudes equal up to sign; the stored connectivity is
    released after the run."""
    for vec, sector in ((T18, 'gamma'), (T24, 'gamma'), (T24, flip_minus_sector(T24)[0])):
        a = am.SectorState(*vec, sector, device='cpu'); b = am.SectorState(*vec, sector, device='cpu', stored=False)
        assert a.stored is not None and b.stored is None and getattr(a.e, '_st', None) is None, (a.stored, b.stored)
        assert abs(a.E - b.E) < 1e-11, (a.E, b.E)
        assert a.residual < 1e-11*max(1, abs(a.E)), a.residual
        codes = sz0_codes(a.N); pa, pb = host(a.amplitudes(codes)), host(b.amplitudes(codes)); s = np.sign(pa @ pb)
        err = float(np.abs(pa - s*pb).max()); assert err < 1e-9, err
        print(f'  stored {a.N} {sector}: format {a.stored} B/entry, E {a.E:.13f} / {b.E:.13f}, steps {a.steps}, residual {a.residual:.1e}, max |psi_stored - psi| {err:.1e}')


def test_from_export():
    """export, then from_export and the CLI rdm with state=DIR: x elementwise, E, star RDM, and the guard against another
    block."""
    import json
    import tempfile
    for vec, sector in ((T24, 'gamma'), (T24, flip_minus_sector(T24)[0])):
        with tempfile.TemporaryDirectory() as d:
            a = am.SectorState(*vec, sector, device='cpu'); am.export(a, d)
            rec = json.load(open(os.path.join(d, 'state.json'))); z = np.load(os.path.join(d, 'state.npz'))
            b = am.SectorState.from_export(d, device='cpu'); c = am.SectorState(*vec, sector, device='cpu', state=d)
            xa, xb, xc = host(a.x), host(b.x), host(c.x)
            assert np.array_equal(xb, xc) and rec['E'] == a.E
            err = float(np.abs(xa - xb).max()); assert err < 1e-15, err
            assert abs(b.E - a.E) < 1e-12 and b.residual < 1e-10, (b.E, a.E, b.residual)
            assert np.array_equal(host(b.representatives()[0]), z['representatives'])
            assert np.abs(host(b.representatives()[1]) - z['amplitude']).max() <= 1e-15*np.abs(z['amplitude']).max()
            ra, rb = a.star_rdm(), b.star_rdm(); drho = max(float(np.abs(ra[p] - rb[p]).max()) for p in ra)
            assert drho < 1e-15, drho
            other = 'gamma' if sector != 'gamma' else flip_minus_sector(T24)[0]
            try:
                am.SectorState(*vec, other, device='cpu', state=d); raise RuntimeError('another block accepted')
            except AssertionError:
                pass
            v = f'{vec[0][0]},{vec[0][1]},{vec[1][0]},{vec[1][1]}'; d2 = os.path.join(d, 'rdm')
            am.main(['rdm', v, sector, d2, 'device=cpu', f'state={d}']); r = json.load(open(os.path.join(d2, 'star_rdm.json')))
            assert r['state_dir'] == d and abs(r['E'] - a.E) < 1e-12 and abs(r['rdm']['trace'] - 1) < 1e-12
            print(f'  from_export 24 {sector}: max |x_solved - x_loaded| {err:.1e}, E {b.E:.13f} (file {rec["E"]:.13f}), '
                  f'residual {b.residual:.1e}, max |rho_solved - rho_loaded| {drho:.1e}, CLI rdm state=DIR trace {r["rdm"]["trace"]:.15f}')


def test_guards():
    """Codes with bits >= N are zero (not looked up); empty inputs give empty outputs."""
    S = am.SectorState(*T12, 'gamma', device='cpu', stored=False); N = S.N
    hi = ((1 << (N//2)) - 2) | (1 << N)                                          # popcount N/2, one bit >= N
    assert bin(hi).count('1') == N//2
    assert host(S.amplitudes(np.array([hi], dtype=np.uint64)))[0] == 0
    assert len(host(S.stabilisers_engine(np.zeros(0, dtype=np.uint64)))) == 0
    assert len(host(S.amplitudes_engine(np.zeros(0, dtype=np.uint64)))) == 0


def test_two_states_one_source():
    """Two blocks of one torus whose engines share a source (one compiled library): amplitudes of the first state
    are unchanged after the second is built and used."""
    a = am.SectorState(*T18, 'gamma', device='cpu', stored=False); codes = sz0_codes(a.N); pa = host(a.amplitudes(codes))
    b = am.SectorState(*T18, flip_minus_sector(T18)[0], device='cpu', stored=False); pb = host(b.amplitudes(codes))
    print(f'  18 gamma and {flip_minus_sector(T18)[0]}: same engine source {a.e.src == b.e.src}')
    pa2 = host(a.amplitudes(codes)); assert np.array_equal(pa, pa2), float(np.abs(pa - pa2).max())
    assert np.array_equal(pb, host(b.amplitudes(codes)))


TESTS = [test_full_space_12_gamma, test_full_space_12_nongamma, test_full_space_18, test_representatives, test_checks_small,
         test_star_rdm_24, test_stored_lanczos, test_from_export, test_guards, test_two_states_one_source]
GPU_TESTS = [test_cpu_gpu_same]

if __name__ == '__main__':
    failed = []
    if '--gpu' in sys.argv[1:]:
        TESTS = TESTS + GPU_TESTS
    else:
        print(f'GPU tests not run (no --gpu): {[f.__name__ for f in GPU_TESTS]}')
    for f in TESTS:
        t0 = time.time()
        try:
            f(); print(f'PASS {f.__name__} ({time.time() - t0:.1f} s)', flush=True)
        except Exception as e:
            failed.append(f.__name__); print(f'FAIL {f.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - len(failed)}/{len(TESTS)} passed' + (f'; failed: {failed}' if failed else ''))
    sys.exit(1 if failed else 0)
