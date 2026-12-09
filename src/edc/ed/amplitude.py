#!/usr/bin/env python3
"""Exact states of one symmetry block of the kagome Heisenberg torus as amplitudes: the lowest state of a SubEngine block
(momentum k, 1D irrep of the little group, spin flip at S_z = 0), its representatives and full-space amplitudes,
psi(sigma) for any configurations through the engine's own representative search, and the reduced density matrix of the
12-site David star from it without holding the S_z space in memory (NQS requests E4 and E2).

H = sum_<ij> S_i.S_j, J = 1.  Conventions of edc.ed.sub: projector P = (1/|G|) sum_g chi(g)^* U(g), U(g)|s> = |g s>,
so a state of the block has psi(g s) = chi(g)^* psi(s); a row holds the coefficient x_r of the normalised orbit state of
its representative r (the minimum of the orbit in the engine's site labels).  Full-space amplitudes:
psi(r) = x_r sqrt(|Stab r| / |G|), and psi(sigma) = chi(g) psi(r) for the element g with g sigma = r that rep_of returns
(phase chi(g)); zero if the orbit of sigma carries no state of the block.  Configurations are 64-bit codes in the site
labels of edc.lattice.clusters.LatticeCluster (bit t = site t, 1 = up); the engine relabels its sites, and the
conversion is applied here.  The star: hexagon about the origin of the LatticeCluster (a hexagon centre), star sites in
the order of edc.ed.star (hexagon sites at 60k degrees, then the tips at 60k + 30 degrees); its RDM is returned by the
number p of up spins in the star, codes with star site 0 as the high bit, as edc.ed.star.

    python -m edc.ed.amplitude export A1x,A1y,A2x,A2y SECTOR OUT_DIR [device=gpu|cpu] [seed=42]
    python -m edc.ed.amplitude rdm A1x,A1y,A2x,A2y SECTOR OUT_DIR [device=gpu] [state=EXPORT_DIR] [compare=E1_star_rdm.npz] [K=16,32]

SECTOR: 'gamma' (trivial irrep X0 at Gamma, spin flip +1) or kx,ky,IRREP,FLIP with k in units of pi (e.g. 1,0,X2,-1).
export writes the representatives (LatticeCluster labels), psi(r), |Stab r| and the record of the checks; rdm writes the
star RDM blocks and their multiplets, of the exported state with state=EXPORT_DIR (no Lanczos run).  The Lanczos run uses
the stored connectivity of SubEngine (released after the run), residual stop 1e-12.  Run from the repository root with PYTHONPATH=src:. ; all numerical execution
belongs on a compute node."""
import json
import math
import os
import sys
import time
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import edc
import edc.ed.sub as edc_sub
from edc.lattice.clusters import LatticeCluster

AMP_CUDA = r'''
extern "C" __global__ void amp_of(const st_t* __restrict__ cfg, const vt* __restrict__ x, vt* __restrict__ out, i64 n, double ginv) {
 i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
 int stab; vt ph; st_t r = rep_of(cfg[i], &stab, &ph); u64 f = (u64)index_of(r); u64 wd = BITS[f >> 6];
 if (!((wd >> (f & 63)) & 1ull)) { out[i] = 0.0; return; }
 i64 j = (i64)RANK[f >> 6] + POPC64(wd & ((1ull << (f & 63)) - 1)); out[i] = ph * x[j] * sqrt((double)stab * ginv); }
extern "C" __global__ void stab_of(const st_t* __restrict__ cfg, int* __restrict__ out, i64 n) {
 i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; int stab; vt ph; rep_of(cfg[i], &stab, &ph); out[i] = stab; }
'''
AMP_C = r'''
void amp_of(const st_t* cfg, const vt* x, vt* out, i64 n, double ginv) {
#pragma omp parallel for schedule(static)
 for (i64 i = 0; i < n; i++) { int stab; vt ph; st_t r = rep_of(cfg[i], &stab, &ph); u64 f = (u64)index_of(r); u64 wd = BITS[f >> 6];
  if (!((wd >> (f & 63)) & 1ull)) { out[i] = 0; continue; }
  i64 j = (i64)RANK[f >> 6] + POPC64(wd & ((1ull << (f & 63)) - 1)); out[i] = ph * x[j] * sqrt((double)stab * ginv); } }
void stab_of(const st_t* cfg, int* out, i64 n) {
#pragma omp parallel for schedule(static)
 for (i64 i = 0; i < n; i++) { int stab; vt ph; rep_of(cfg[i], &stab, &ph); out[i] = stab; } }
'''


def parse_sector(text):
    """'gamma' or 'kx,ky,IRREP,FLIP' (k in units of pi) -> (k, irrep, flip); a tuple (k, irrep, flip) is returned as it is."""
    if isinstance(text, tuple):
        return (float(text[0][0]), float(text[0][1])), text[1], int(text[2])
    if text == 'gamma':
        return (0.0, 0.0), 'X0', 1
    kx, ky, ir, fl = text.split(',')
    return (float(kx)*math.pi, float(ky)*math.pi), ir, int(fl)


def star_sites(cl):
    """Sites of the David star of cl ('kagome' LatticeCluster) about the hexagon centre at the origin, edc.ed.star order."""
    out = []
    for rad, deg in [(0.5, 60*k) for k in range(6)] + [(math.sqrt(3)/2, 60*k + 30) for k in range(6)]:
        x, y = rad*math.cos(math.radians(deg)), rad*math.sin(math.radians(deg))
        f1, f2 = x - y/math.sqrt(3), 2*y/math.sqrt(3)                 # lattice coordinates, a1 = (1, 0), a2 = (1/2, sqrt 3/2)
        out.append(cl._site_at(Fraction(round(2*f1), 2), Fraction(round(2*f2), 2)))
    return out


def star_check(cl, star):
    """The geometry checks of edc.ed.star.torus_star on a LatticeCluster."""
    from edc.ed.star import star as star_geometry
    _, bonds = star_geometry(); S = set(star); tb = {(min(a, b), max(a, b)) for a, b in cl.bonds(1)}
    img = [(min(star[i], star[j]), max(star[i], star[j])) for i, j in bonds]
    extra = sorted(b for b in tb if b[0] in S and b[1] in S and b not in set(img))
    ext = {b for a, b in list(tb) + [(j, i) for i, j in tb] if a in S and b not in S}
    chk = dict(distinct_sites=len(S) == 12, star_bonds_on_torus=all(b in tb for b in img) and len(set(img)) == 18,
               extra_bonds_among_star_sites=[list(b) for b in extra], external_neighbours=len(ext), external_neighbours_bulk=12)
    chk['passed'] = bool(chk['distinct_sites'] and chk['star_bonds_on_torus'] and not extra)
    chk['environment_bulk'] = chk['external_neighbours'] == 12
    return chk


class SectorState:
    """The lowest state of one block of the kagome Heisenberg torus (A1, A2) and its amplitudes.  state=DIR: the state
    written by `export` in DIR instead of a new Lanczos run (from_export)."""

    def __init__(self, A1, A2, sector='gamma', device='gpu', seed=42, stored=True, state=None):
        from gapcert.local import lanczos_vector
        t0 = time.time()
        self.cl = cl = LatticeCluster('kagome', A1, A2); self.N = N = cl.N; self.nup = N//2; self.device = device
        self.k, self.irrep, self.flip = parse_sector(sector)
        ks = np.array(cl.momenta()); dk = np.abs((ks - np.array(self.k) + math.pi) % (2*math.pi) - math.pi).max(axis=1)
        assert dk.min() < 1e-9, f'k = {self.k} is not a momentum of this torus'
        # stored connectivity for the Lanczos run only (released after it); a loaded state needs no products but one
        self.e = e = edc_sub.SubEngine(cl.heisenberg(1.0), self.nup, cl, self.k, self.irrep, self.flip, device=device,
                                       store_states=True, stored=stored if state is None else False)
        assert e.real, 'only blocks with real characters'
        self.xp = e.xp; self.G = e.group_order; self.dim = e.dim; self.build_seconds = time.time() - t0
        self.order = np.array(e._order, dtype=np.int64)                 # engine bit i <- site order[i]
        self.new = np.array([e._new[t] for t in range(N)], dtype=np.int64)
        if state is None:
            t1 = time.time(); self.x, self.E, self.residual, self.steps = lanczos_vector(e, seed, rtol=1e-12, res_max=1e-11)
            self.solve_seconds = time.time() - t1; self.seed = seed; self.state_dir = None
            self.stored = getattr(e, 'stored_format', None) if getattr(e, '_st', None) is not None else None
            if getattr(e, '_st', None) is not None:
                del e._st
                if device == 'gpu':
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
        if device == 'gpu':
            import cupy as cp
            # the engine's module comes from the stored source when the stored connectivity was planned: the same source
            # here, so every global that _bind_gpu writes exists in this module too
            mod = cp.RawModule(code=(e._stored_src or e.src) + AMP_CUDA, options=('-std=c++17',)); e._bind_gpu(mod)
            self._amp, self._stab, self._mod = mod.get_function('amp_of'), mod.get_function('stab_of'), mod
        else:
            import ctypes
            lib, _, _ = edc.compile_source(e.src + AMP_C, 'subamp'); e._bind_cpu(lib)
            lib.amp_of.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64, ctypes.c_double]
            lib.stab_of.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int64]
            self._lib = lib
        self.star = star_sites(cl)
        if state is not None:
            self._load(state)

    @classmethod
    def from_export(cls, path, device='gpu'):
        """The state written by `export` in path (state.npz and state.json): the torus and block from state.json, the
        engine built, nothing solved."""
        rec = json.load(open(Path(path)/'state.json'))
        return cls(rec['A1'], rec['A2'], (tuple(rec['k']), rec['irrep'], rec['flip']), device, state=path)

    def _load(self, path):
        """x_r = psi(r) sqrt(|G| / |Stab r|) in row order from state.npz.  Checks: the representatives and stabilisers are
        the engine's rows, psi(r) read back through amp_of equals the file, sum_r x_r^2 = 1; one product gives E = <x|H|x>
        and the residual |H x - E x|, compared with state.json."""
        xp = self.xp; t1 = time.time(); path = Path(path); rec = json.load(open(path/'state.json')); z = np.load(path/'state.npz')
        assert (rec['A1'], rec['A2'], rec['irrep'], rec['flip']) == (list(map(int, self.cl.M[:, 0])), list(map(int, self.cl.M[:, 1])), self.irrep, self.flip), 'state.json: another torus or block'
        assert np.abs(np.array(rec['k']) - np.array(self.k)).max() < 1e-12, 'state.json: another momentum'
        reps = z['representatives'].astype(np.uint64); amp = z['amplitude'].astype(np.float64); stab = z['stabiliser'].astype(np.int64)
        assert len(reps) == self.dim, f'state.npz: {len(reps)} rows, the block has {self.dim}'
        host = lambda a: a.get() if hasattr(a, 'get') else np.asarray(a)
        st = (self.e.dev['ST'] if self.device == 'gpu' else self.e.arrs['ST'])[:self.dim]
        assert np.array_equal(host(self.from_engine(st)), reps), 'state.npz: representatives differ from the engine rows'
        assert np.array_equal(host(self.stabilisers_engine(st)).astype(np.int64), stab), 'state.npz: stabilisers differ'
        x = amp*np.sqrt(self.G/stab.astype(np.float64)); self.x = xp.asarray(np.ascontiguousarray(x))
        back = host(self.amplitudes_engine(st)); norm = float(x @ x)
        assert np.abs(back - amp).max() <= 1e-15*np.abs(amp).max(), 'psi(r) read back differs from state.npz'
        assert abs(norm - 1) < 1e-12, f'norm {norm}'
        y = xp.zeros_like(self.x); self.e.matvec(self.x, y); E = float(host(xp.dot(self.x, y)))
        res = float(host(xp.linalg.norm(y - E*self.x)))
        assert abs(E - rec['E']) < 1e-10*max(1.0, abs(E)), f'<x|H|x> = {E}, state.json E = {rec["E"]}'
        self.E, self.residual, self.steps, self.seed = E, res, rec.get('lanczos_steps'), rec.get('seed')
        self.solve_seconds = time.time() - t1; self.state_dir = str(path); self.stored = None
        self.loaded = dict(file_E=rec['E'], file_residual=rec.get('residual'), norm=norm, readback_max_abs=float(np.abs(back - amp).max()))

    # ------------------------------------------------------------------ labels
    def to_engine(self, c):
        xp = self.xp; c = xp.asarray(c, dtype=xp.uint64); out = xp.zeros_like(c)
        for i, t in enumerate(self.order.tolist()):
            out |= ((c >> xp.uint64(t)) & xp.uint64(1)) << xp.uint64(i)
        return out

    def from_engine(self, c):
        xp = self.xp; c = xp.asarray(c, dtype=xp.uint64); out = xp.zeros_like(c)
        for i, t in enumerate(self.order.tolist()):
            out |= ((c >> xp.uint64(i)) & xp.uint64(1)) << xp.uint64(t)
        return out

    # ------------------------------------------------------------------ amplitudes
    def _bind(self):
        """Point the amp module's table globals at this engine's tables before every call: an identical source (same torus
        and group, another block) is one compiled library with one set of globals, which the newest state would own."""
        if self.device == 'gpu':
            self.e._bind_gpu(self._mod)
        else:
            self.e._bind_cpu(self._lib)

    def amplitudes_engine(self, c):
        """psi of configurations given in the engine's labels (each with nup up spins), on the engine's device."""
        xp = self.xp; c = xp.ascontiguousarray(xp.asarray(c, dtype=xp.uint64)); n = len(c); out = xp.empty(n, dtype=xp.float64)
        if n == 0:
            return out
        self._bind()
        if self.device == 'gpu':
            b = 256; self._amp(((n + b - 1)//b,), (b,), (c, self.x, out, np.int64(n), np.float64(1.0/self.G)))
        else:
            x = np.ascontiguousarray(self.x)                             # held while the C call reads it
            self._lib.amp_of(c.ctypes.data, x.ctypes.data, out.ctypes.data, n, 1.0/self.G)
        return out

    def amplitudes(self, c):
        """psi of configurations in LatticeCluster labels; zero for configurations without N/2 up spins."""
        xp = self.xp; c = xp.asarray(c, dtype=xp.uint64)
        ok = (_popcount(c, xp) == self.nup) & (c < xp.uint64(1 << self.N) if self.N < 64 else True)
        safe = xp.where(ok, c, xp.uint64((1 << self.nup) - 1))
        return xp.where(ok, self.amplitudes_engine(self.to_engine(safe)), 0.0)

    def stabilisers_engine(self, c):
        xp = self.xp; c = xp.ascontiguousarray(xp.asarray(c, dtype=xp.uint64)); n = len(c); out = xp.empty(n, dtype=xp.int32)
        if n == 0:
            return out
        self._bind()
        if self.device == 'gpu':
            b = 256; self._stab(((n + b - 1)//b,), (b,), (c, out, np.int64(n)))
        else:
            self._lib.stab_of(c.ctypes.data, out.ctypes.data, n)
        return out

    def representatives(self):
        """(representatives in LatticeCluster labels, psi(r), |Stab r|) in row order."""
        st = self.e.dev['ST'] if self.device == 'gpu' else self.e.arrs['ST']
        st = st[:self.dim]
        return self.from_engine(st), self.amplitudes_engine(st), self.stabilisers_engine(st)

    # ------------------------------------------------------------------ checks
    def checks(self, nsample=4096, rng=None):
        """Normalisation over the full space, symmetry, spin flip and local energy on sampled configurations."""
        xp = self.xp; rng = rng or np.random.default_rng(12345); host = lambda a: a.get() if hasattr(a, 'get') else np.asarray(a)
        reps, amp, stab = self.representatives()
        norm = float(xp.sum((self.G/stab.astype(xp.float64))*amp*amp))
        rows = rng.choice(self.dim, size=min(nsample, self.dim), replace=False)
        perms, chars, ops = self.cl.group(self.k, self.irrep); perms = np.array(perms); chars = np.array(chars)
        assert np.abs(chars.imag).max() < 1e-12
        g = rng.integers(0, len(perms), size=len(rows)); sig0 = host(reps)[rows]
        sig = _permute_host(sig0, perms[g])                                         # sampled configurations: images of representatives
        a = host(self.amplitudes(xp.asarray(sig)))
        h = rng.integers(0, len(perms), size=len(rows)); hs = _permute_host(sig, perms[h])
        ah = host(self.amplitudes(xp.asarray(hs)))
        sym = float(np.abs(ah - chars.real[h]*a).max())                             # real characters: no convention ambiguity
        full = np.uint64((1 << self.N) - 1); af = host(self.amplitudes(xp.asarray(sig ^ full)))
        flip = float(np.abs(af - self.flip*a).max())
        bonds = np.array(self.cl.bonds(1), dtype=np.int64); Hs = np.zeros(len(sig))
        for i, j in bonds.tolist():                                                 # H psi on the sampled configurations
            bi = (sig >> np.uint64(i)) & np.uint64(1); bj = (sig >> np.uint64(j)) & np.uint64(1); d = bi != bj
            Hs += np.where(d, -0.25, 0.25)*a
            sw = sig ^ ((np.uint64(1) << np.uint64(i)) | (np.uint64(1) << np.uint64(j)))
            Hs += np.where(d, 0.5, 0.0)*host(self.amplitudes(xp.asarray(np.where(d, sw, sig))))
        r = Hs - self.E*a; w = a*a; big = np.abs(a) > 1e-6
        return dict(full_space_norm=norm, sampled=len(rows), symmetry_max_abs=sym, spin_flip_max_abs=flip,
                    residual_rms_over_amplitude_rms=float(np.sqrt((r*r).sum()/max(w.sum(), 1e-300))),
                    local_energy_max_abs_deviation=float(np.abs(r[big]/a[big]).max()) if big.any() else None,
                    local_energy_amplitude_threshold=1e-6)

    def record(self):
        perms, chars, ops = self.cl.group(self.k, self.irrep)
        return dict(A1=list(map(int, self.cl.M[:, 0])), A2=list(map(int, self.cl.M[:, 1])), N=self.N, nup=self.nup,
                    k=list(self.k), irrep=self.irrep, flip=self.flip, point_ops=ops,
                    irrep_characters={o: [float(complex(v).real), float(complex(v).imag)] for o, v in self.cl.irrep_table(self.k)[self.irrep].items()},
                    group_order=self.G, dim=self.dim, E=self.E, residual=self.residual, lanczos_steps=self.steps, seed=self.seed,
                    state_dir=self.state_dir, stored_format=self.stored, **({'loaded': self.loaded} if self.state_dir else {}),
                    star_sites=self.star, star_geometry=star_check(self.cl, self.star), device=self.device,
                    seconds=dict(build=round(self.build_seconds, 1), solve=round(self.solve_seconds, 1)),
                    code=os.environ.get('EDC_CODE_SHA', 'unrecorded'),
                    conventions='psi(g s) = chi(g)^* psi(s); psi(r) = x_r sqrt(|Stab r|/|G|); configurations in LatticeCluster labels, bit t = site t, 1 = up')

    # ------------------------------------------------------------------ star RDM (E2)
    def star_rdm(self, chunk_bytes=8 << 30):
        """{p: rho_p} of the star in this state, rows and columns in the order of edc.ed.star codes with p up spins."""
        from edc.ed.star import _rank
        xp = self.xp; star = self.star; k = len(star); env = [t for t in range(self.N) if t not in set(star)]; ne = len(env)
        codes, _ = _rank(k); out = {}
        star_eng = self.new[star]; env_eng = self.new[env]
        e_all = xp.arange(1 << ne, dtype=xp.uint64); e_pc = _popcount(e_all, xp)
        for p in range(k + 1):
            m = self.nup - p
            if not 0 <= m <= ne:
                continue
            a = xp.asarray(codes[p].astype(np.uint64)); SP = xp.zeros_like(a)
            for i in range(k):
                SP |= ((a >> xp.uint64(k - 1 - i)) & xp.uint64(1)) << xp.uint64(int(star_eng[i]))
            ec = e_all[e_pc == m]; EP = xp.zeros_like(ec)
            for u in range(ne):
                EP |= ((ec >> xp.uint64(u)) & xp.uint64(1)) << xp.uint64(int(env_eng[u]))
            del ec
            step = max(1, int(chunk_bytes//(16*len(SP)))); rho = xp.zeros((len(SP), len(SP)))
            for c0 in range(0, len(EP), step):
                cfg = (SP[:, None] | EP[None, c0:c0 + step]).ravel()
                Psi = self.amplitudes_engine(cfg).reshape(len(SP), -1); del cfg
                rho += Psi @ Psi.T; del Psi
            out[p] = rho.get() if hasattr(rho, 'get') else rho
            del SP, EP, rho
        return out


_POPC = None


def _popcount(c, xp):
    """Bits set in every 64-bit code (int64): numpy bitwise_count on the host, __popcll on the GPU."""
    global _POPC
    c = xp.asarray(c).astype(xp.uint64, copy=False)
    if xp is np:
        return np.bitwise_count(c).astype(np.int64)
    if _POPC is None:
        _POPC = xp.ElementwiseKernel('uint64 x', 'int64 c', 'c = __popcll(x)', 'edc_amp_popc')
    return _POPC(c)


def _permute_host(codes, perms):
    """Row-wise site permutations of host codes: bit t of the code goes to bit perms[row][t] (gapcert perm_op convention)."""
    out = np.zeros_like(codes)
    for t in range(perms.shape[1]):
        out |= ((codes >> np.uint64(t)) & np.uint64(1)) << perms[:, t].astype(np.uint64)
    return out


def export(S, out, rec=None):
    """state.npz (representatives in LatticeCluster labels, psi(r), |Stab r|, row order) and state.json (record, checks)."""
    host = lambda v: v.get() if hasattr(v, 'get') else np.asarray(v)
    out = Path(out); rec = S.record() if rec is None else rec
    t0 = time.time(); rec['checks'] = S.checks(); rec['seconds']['checks'] = round(time.time() - t0, 1)
    reps, amp, stab = S.representatives()
    np.savez(out / 'state.npz', representatives=host(reps), amplitude=host(amp), stabiliser=host(stab).astype(np.uint16))
    with open(out / 'state.json', 'w') as f:
        json.dump(rec, f, indent=1)
    return rec


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 4 or argv[0] not in ('export', 'rdm'):
        raise SystemExit(__doc__)
    a = list(map(int, argv[1].split(','))); A1, A2 = a[:2], a[2:]; out = Path(argv[3]); out.mkdir(parents=True, exist_ok=True)
    opt = dict(x.split('=', 1) for x in argv[4:])
    S = SectorState(A1, A2, argv[2], opt.get('device', 'gpu'), int(opt.get('seed', 42)), state=opt.get('state'))
    rec = S.record(); print(json.dumps(rec), flush=True)
    host = lambda v: v.get() if hasattr(v, 'get') else np.asarray(v)
    if argv[0] == 'export':
        rec = export(S, out, rec); name = None
    else:
        import edc.ed.star as es
        t0 = time.time(); raw = S.star_rdm(); rec['seconds']['rdm'] = round(time.time() - t0, 1)
        avg, asym = es.c6v_average(raw); lam_max = max(float(np.linalg.eigvalsh(R).max()) for R in avg.values())
        eig = {p: np.linalg.eigh((R + R.T)/2) for p, R in avg.items()}
        groups = es.multiplets(eig, 1e-8*lam_max, descending=True)
        Ks = tuple(int(x) for x in opt.get('K', '16,32').split(','))
        rec['rdm'] = dict(trace=sum(float(np.trace(R)) for R in raw.values()), c6v_breaking_raw=asym,
                          min_eigenvalue=min(float(w.min()) for w, _ in eig.values()),
                          groups=[{x: g[x] for x in ('value', 'spread', 'dimension', 'dims_by_p', 'spin', 'c6v', 'inconsistent', 'negative_multiplicities')} for g in groups],
                          top_cuts=es.top_cuts(groups, Ks))
        if 'compare' in opt:
            ref = np.load(opt['compare'])
            rec['rdm']['compare'] = dict(file=opt['compare'], max_abs_difference_raw=max(float(np.abs(raw[p] - ref[f'rho_raw_{p}']).max()) for p in raw))
        members = np.array([m for g in groups for m in g['members']])
        np.savez(out / 'star_rdm.npz', members=members, eigenvalues=np.array([eig[p][0][j] for p, j in members]),
                 **{f'eigenvectors_{p}': eig[p][1] for p in eig}, **{f'rho_raw_{p}': R for p, R in raw.items()})
        name = 'star_rdm.json'
    if name:
        with open(out / name, 'w') as f:
            json.dump(rec, f, indent=1)
    print(json.dumps({x: rec[x] for x in rec if x in ('E', 'residual', 'checks', 'star_geometry')}, indent=1))


if __name__ == '__main__':
    main()
