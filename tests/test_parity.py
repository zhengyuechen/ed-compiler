#!/usr/bin/env python3
"""edc.ed.parity checked against the sealed definition of E7 (AI-assisted-discovery/NQS/results/
2026-12-09_e7-36d-parity-spectrum/README.md), computed here on the full S_z = 0 space of small tori with the explicit product
chi_S(sigma) = prod_{i in S} sigma_i^z, sigma^z = +1 for up and -1 for down (no popcount formula):
    c_S = sum |psi| psi chi_S,  m_S = sum psi^2 chi_S,  F_S = sum_t lambda_t chi_{t(S)},
    E[sgn psi F_S], E[F_S], E[F_S F_T] in the |psi|^2 measure, and R^2 (centered normal equations, and a direct weighted
    least-squares fit on the full space).
lambda_t is measured here on the vector.  The partial Walsh-Hadamard path (default) and the brute-force path of Sweeper
are compared mask by mask with this reference, including odd-degree masks of a block with spin flip -1 (the sign
(-1)^|M| that the brute-force kernel missed: a fix of the implementation; the sealed definition is unchanged).
States: exported with edc.ed.amplitude.export and read back with from_export, so every path sees the same vector.
CPU tests by default; --gpu adds the GPU tests (bit-identical sums on CPU and GPU).  Run from the repository root with
PYTHONPATH=src:. on a compute node."""
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (ROOT, os.path.join(ROOT, 'src'), os.path.join(ROOT, 'tests')):
    if d not in sys.path:
        sys.path.insert(0, d)

import edc.ed.amplitude as am                                               # noqa: E402
import edc.ed.parity as par                                                 # noqa: E402
from edc.lattice.clusters import LatticeCluster                             # noqa: E402
from test_amplitude import flip_minus_sector, sz0_codes, own_star, host     # noqa: E402

T12 = ((2, 0), (0, 2)); T18 = ((2, -2), (-2, -1)); T24 = ((1, 2), (-3, 2))
TOL = 1e-13
NOTE = ('sign: chi_M = (-1)^|M| (-1)^popc(sigma & M) is a fix of the implementation (the brute-force kernel had dropped '
        '(-1)^|M|); the sealed definition of E7 is unchanged')
_STATES = {}


# ---------------------------------------------------------------------------------------------------------------------
# reference (no edc.ed.parity code)
def state(vec, sector, device='cpu'):
    """The exported state of the block, read back with from_export (cached per torus, block and device)."""
    key = (vec, sector, device)
    if key not in _STATES:
        dkey = (vec, sector)
        if dkey not in _STATES:
            d = tempfile.mkdtemp(prefix='edc_parity_'); am.export(am.SectorState(*vec, sector, device='cpu'), d); _STATES[dkey] = d
        _STATES[key] = am.SectorState.from_export(_STATES[dkey], device=device)
    return _STATES[key]


class Full:
    """The state on every S_z = 0 configuration, sigma^z as a +-1 matrix, and the translations with lambda_t measured."""

    def __init__(self, S):
        self.S = S; N = S.N; self.codes = sz0_codes(N); self.psi = host(S.amplitudes(self.codes))
        self.sig = np.where(((self.codes[:, None] >> np.arange(N)[None, :]) & 1) == 1, 1, -1).astype(np.int8)
        self.ws = np.abs(self.psi)*self.psi; self.wu = self.psi*self.psi
        perms, _, ops = S.cl.group(S.k, S.irrep); nt = S.cl.n1*S.cl.m; assert ops[0] == 'E'
        self.trans = np.array(perms[:nt]); self.lam = []
        for p in self.trans:                                                      # (T sigma)_{t(i)} = sigma_i, lambda from the vector
            img = np.zeros_like(self.codes)
            for i, q in enumerate(p):
                img |= ((self.codes >> i) & 1) << int(q)
            lam = float(self.psi[np.searchsorted(self.codes, img)] @ self.psi); assert abs(abs(lam) - 1) < 1e-10, lam
            self.lam.append(round(lam))
        self.lam = np.array(self.lam, dtype=float)

    def chi(self, M):
        sites = [i for i in range(self.S.N) if (M >> i) & 1]
        return np.prod(self.sig[:, sites], axis=1, dtype=np.int64) if sites else np.ones(len(self.codes), dtype=np.int64)

    def c_m(self, M):
        x = self.chi(M); return float(self.ws @ x), float(self.wu @ x)

    def image(self, t, M):
        return sum(1 << int(self.trans[t][i]) for i in range(self.S.N) if (M >> i) & 1)

    def F(self, M):
        return sum(self.lam[t]*self.chi(self.image(t, M)) for t in range(len(self.trans)))

    def fit(self, sel):
        """E[sgn F], E[F], E[F F'] and R^2 (centered normal equations), and R^2 of a direct weighted fit."""
        Fs = np.stack([self.F(M) for M in sel], axis=1).astype(float); w = self.wu; sgn = np.sign(self.psi)
        y = self.ws @ Fs; EF = w @ Fs; G = Fs.T @ (w[:, None]*Fs); c0 = float(self.ws.sum())
        C = G - np.outer(EF, EF); b = y - c0*EF; r2 = float(b @ np.linalg.pinv(C, rcond=1e-12) @ b/(1 - c0**2))
        X = np.concatenate([np.ones((len(w), 1)), Fs], axis=1)*np.sqrt(w)[:, None]
        a, *_ = np.linalg.lstsq(X, sgn*np.sqrt(w), rcond=None); res = float(((sgn*np.sqrt(w) - X @ a)**2).sum())
        return dict(y=y, EF=EF, G=G, R2=r2, R2_lstsq=1 - res/(1 - c0**2))


def module_terms(sel, c, m, lam, img):
    """E[sgn F], E[F], E[F F'] as edc.ed.parity.fit forms them from c and m (its docstring's identities)."""
    T = img.T; s = np.array(sel, dtype=np.uint64); U = img.all(s); n = len(sel); G = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            G[a, b] = G[b, a] = T*sum(lam[u]*m[int(s[a] ^ U[u, b])] for u in range(T))
    return np.array([T*c[x] for x in sel]), np.array([m[x]*lam.sum() for x in sel]), G


def test_masks(F, rng, n=120):
    """Masks of every kind: empty, star only, environment only, mixed, odd and even degree, up to all sites."""
    S = F.S; N = S.N; star = S.star; env = [t for t in range(N) if t not in star]; out = {0, (1 << N) - 1}
    for d in range(1, 13):
        for _ in range(3):
            out.add(sum(1 << t for t in rng.choice(star, size=d, replace=False)))
    for _ in range(n):
        d = int(rng.integers(1, N)); out.add(sum(1 << int(t) for t in rng.choice(N, size=d, replace=False)))
    if env:
        for _ in range(10):
            d = int(rng.integers(1, len(env) + 1)); out.add(sum(1 << int(t) for t in rng.choice(env, size=d, replace=False)))
    return sorted(out)


def sectors(vec):
    return [('gamma', 'singlet Gamma X0 +1'), (flip_minus_sector(vec)[0], 'flip -1 ' + flip_minus_sector(vec)[0])]


# ---------------------------------------------------------------------------------------------------------------------
def test_sums_against_definition():
    """c_M, m_M and the star marginals of both methods against the explicit product, on 12, 18 and 24 sites."""
    print('  ' + NOTE)
    rng = np.random.default_rng(20261209)
    for vec in (T12, T18, T24):
        for sector, label in sectors(vec):
            S = state(vec, sector); F = Full(S); masks = test_masks(F, rng)
            ref = np.array([F.c_m(M) for M in masks]); deg = np.array([bin(M).count('1') for M in masks])
            W = par.Sweeper(S, te=64)
            for method in ('wht', 'brute'):
                cs, _, g, h, st = W.sweep(masks, marginals=True, method=method); _, mu, _, _, _ = W.sweep(unsigned_masks=masks, method=method)
                dc, dm = float(np.abs(cs - ref[:, 0]).max()), float(np.abs(mu - ref[:, 1]).max())
                assert dc < TOL and dm < TOL, (vec, sector, method, dc, dm)
                if method == 'wht':
                    gs = np.zeros(4096); hs = np.zeros(4096); acode = np.zeros(len(F.codes), dtype=np.int64)
                    for i, t in enumerate(S.star):
                        acode |= ((F.codes >> t) & 1) << (11 - i)
                    np.add.at(gs, acode, F.ws); np.add.at(hs, acode, F.wu)
                    dg = max(float(np.abs(g - gs).max()), float(np.abs(h - hs).max())); assert dg < TOL, dg
                print(f'  {S.N} {label} {method}: {len(masks)} masks, max |c - def| {dc:.1e}, max |m - def| {dm:.1e}'
                      + (f', marginals {dg:.1e}' if method == 'wht' else ''))
            odd = deg % 2 == 1; big = int(np.argmax(np.abs(ref[:, 0])*odd))
            print(f'    largest odd-degree |c|: degree {deg[big]}, c (definition) {ref[big, 0]:+.15f}, without (-1)^|M| it would be {-ref[big, 0]:+.15f}')
            if S.flip == 1:
                assert np.abs(ref[odd, 0]).max() < TOL                          # flip +1: odd-degree c vanish
            else:
                assert np.abs(ref[~odd, 0]).max() < TOL and np.abs(ref[odd, 0]).max() > 1e-6   # flip -1: odd-degree c carry the signal


POOL_HIST = {4: 6, 5: 6, 6: 6, 7: 6}      # random pools on 18 and 24 sites: the local histogram cannot be filled there


def test_pools_cannot_fill():
    """The sealed pool histogram on 18 sites (more degree-3 classes than lie outside the stars): random_pools raises
    instead of looping."""
    S = state(T18, 'gamma'); trans, _ = par.translations(S); img = par.Images(trans, S.N)
    reps = par.local_candidates(S.star, img); hist = {}
    for x in reps:
        hist[bin(x).count('1')] = hist.get(bin(x).count('1'), 0) + 1
    stars = img.all(par.star_code_masks(S.star, [(1 << 12) - 1]))[:, 0].tolist()
    try:
        par.random_pools(S.N, stars, img, hist, 1, par.SEED); raise AssertionError('no error')
    except RuntimeError as e:
        print(f'  18 sites, local histogram {hist}: {e}')


def test_run_against_definition():
    """run() with method wht and brute on 18 and 24 sites (random pools with the histogram POOL_HIST): the section 6 checks, the selections and R^2 of both methods,
    and E[sgn psi F], E[F], E[F F'] and R^2 of the local fit and of three random pools against the full-space definition."""
    print('  ' + NOTE)
    for vec in (T18, T24):
        for sector, label in sectors(vec):
            S = state(vec, sector); F = Full(S); recs = {}
            v = (list(vec[0]), list(vec[1]))
            for method in ('wht', 'brute'):
                with tempfile.TemporaryDirectory() as d:
                    t0 = time.time(); recs[method] = par.run(*v, (S.k, S.irrep, S.flip), d, pools=12, device='cpu', state=_STATES[(vec, sector)],
                                                             method=method, pool_hist=POOL_HIST)
                    print(f'  {S.N} {label} run {method}: {time.time() - t0:.1f} s')
            a, b = recs['wht'], recs['brute']; ch = a['checks']
            print(f"    checks (wht): {json.dumps({x: ch[x] for x in ch if x != 'degree_1_2_c'})}")
            assert abs(a['norm'] - 1) < 1e-12 and ch['parity_forbidden_max_abs_c'] < TOL and ch['kernel_vs_wht_max_abs'] < TOL
            assert ch['translation_covariance_max_abs'] < TOL
            if S.flip == -1 and abs(F.lam.sum()) < 1e-12:
                assert ch['plain_sum_over_translates_max_abs'] < TOL
            for x in ('parity_forbidden_max_abs_c', 'kernel_vs_wht_max_abs', 'translation_covariance_max_abs'):
                assert b['checks'][x] < TOL, (x, b['checks'][x])
            assert [s['code'] for s in a['local']['selected']] == [s['code'] for s in b['local']['selected']]
            assert [r['selected'] for r in a['random']] == [r['selected'] for r in b['random']]
            dl = abs(a['local']['R2'] - b['local']['R2']); dr = max(abs(x['R2'] - y['R2']) for x, y in zip(a['random'], b['random']))
            same = a['local']['R2'] == b['local']['R2'] and all(x['R2'] == y['R2'] for x, y in zip(a['random'], b['random']))
            print(f"    R2_local {a['local']['R2']:.15f} (wht) / {b['local']['R2']:.15f} (brute), |diff| {dl:.1e}; "
                  f"random pools max |diff| {dr:.1e}; bitwise equal: {same}")
            assert dl < 1e-12 and dr < 1e-12
            # the fits against the definition
            img = par.Images(F.trans, S.N); W = par.Sweeper(S)
            star_mask = lambda code: sum(1 << S.star[i] for i in range(12) if (code >> (11 - i)) & 1)
            fits = [('local', [star_mask(s['code']) for s in a['local']['selected']], a['local']['R2'])]
            fits += [(f"pool {r['pool']}", [int(x, 16) for x in r['selected']], r['R2']) for r in a['random'][:3]]
            for name, sel, r2 in fits:
                need = sorted(set(sel) | set(par.gram_masks(sel, img)) | {0})
                cs, _, _, _, _ = W.sweep(sel); _, ms, _, _, _ = W.sweep(unsigned_masks=need)
                y, EF, G = module_terms(sel, dict(zip(sel, cs)), dict(zip(need, ms)), F.lam, img); ref = F.fit(sel)
                e = max(float(np.abs(y - ref['y']).max()), float(np.abs(EF - ref['EF']).max()), float(np.abs(G - ref['G']).max()))
                print(f"    {name}: max |E-terms - def| {e:.1e}, R2 run {r2:.15f}, definition {ref['R2']:.15f} (|diff| {abs(r2 - ref['R2']):.1e}), "
                      f"direct lstsq {ref['R2_lstsq']:.12f}")
                assert e < TOL, (name, e)
                assert abs(r2 - ref['R2']) < 1e-11 and abs(r2 - ref['R2_lstsq']) < 1e-8, (name, r2, ref['R2'], ref['R2_lstsq'])


def test_reproducible():
    """Partial-WHT sums bit-identical across repeated runs and chunk sizes (tiles fixed by te, not by the chunk)."""
    rng = np.random.default_rng(3); S = state(T24, flip_minus_sector(T24)[0]); F = Full(S); masks = test_masks(F, rng, 400)
    W = par.Sweeper(S, te=64); one = W.sweep(masks, masks, marginals=True); two = W.sweep(masks, masks, marginals=True)
    small = par.Sweeper(S, chunk_bytes=1 << 16, te=64).sweep(masks, masks, marginals=True)
    for x, y, z in zip(one[:4], two[:4], small[:4]):
        assert np.array_equal(x, y) and np.array_equal(x, z)
    print(f'  {len(masks)} masks, te 64: repeated and small chunks bit-identical')


def test_gpu_bitwise():
    """The same exported state on CPU and GPU: amplitudes, Partial-WHT sums and marginals bit-identical; run() equal."""
    import cupy as cp
    for vec in (T18, T24):
        for sector, label in sectors(vec):
            a, b = state(vec, sector, 'cpu'), state(vec, sector, 'gpu'); codes = sz0_codes(a.N)
            pa, pb = host(a.amplitudes(codes)), host(b.amplitudes(cp.asarray(codes))); assert np.array_equal(pa, pb), float(np.abs(pa - pb).max())
            masks = test_masks(Full(a), np.random.default_rng(5), 300)
            for te in (64, par.TE):
                ra = par.Sweeper(a, te=te).sweep(masks, masks, marginals=True); rb = par.Sweeper(b, te=te).sweep(masks, masks, marginals=True)
                for x, y in zip(ra[:4], rb[:4]):
                    assert np.array_equal(x, y), float(np.abs(x - y).max())
            rbr = par.Sweeper(b).sweep(masks, masks, method='brute'); dbr = float(np.abs(rbr[0] - ra[0]).max())
            assert dbr < TOL, dbr
            recs = {}
            for dev in ('cpu', 'gpu'):
                with tempfile.TemporaryDirectory() as d:
                    recs[dev] = par.run([*vec[0]], [*vec[1]], (a.k, a.irrep, a.flip), d, pools=12, device=dev, state=_STATES[(vec, sector)],
                                       pool_hist=POOL_HIST)
            same = recs['cpu']['local']['R2'] == recs['gpu']['local']['R2'] and all(x['R2'] == y['R2'] for x, y in zip(recs['cpu']['random'], recs['gpu']['random']))
            print(f"  {a.N} {label}: amplitudes and sums bit-identical; GPU brute vs WHT {dbr:.1e}; run R2_local {recs['gpu']['local']['R2']:.15f}, "
                  f'CPU and GPU R2 bitwise equal: {same}')
            assert same


TESTS = [test_sums_against_definition, test_pools_cannot_fill, test_run_against_definition, test_reproducible]
GPU_TESTS = [test_gpu_bitwise]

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
