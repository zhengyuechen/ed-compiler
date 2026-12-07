#!/usr/bin/env python3
"""Kagome tori with a pi spin twist on the GPU (analytic stage A15 at 36d).

Twist character chi on the period lattice L = span(A1, A2): a path that winds n1 A1 + n2 A2 multiplies S^+_a S^-_b by
exp(i pi (n1 t1 + n2 t2)), t in {0, 1}^2.  At pi the Hamiltonian is real in a seam gauge:
  * choose a basis (B1, B2) of L with chi(B1) = 0, chi(B2) = pi and B1 = g e with e a primitive lattice vector and g
    as large as possible;
  * v = coefficient of B2 in a position; the bonds that cross the line v = v0 (v0 between two rows of sites) get
    J [S^z S^z - (S^x S^x + S^y S^y)], every other bond J S.S;
  * the Hamiltonian conserves S^z and commutes with the g translations along e (momentum K in Z_g).
t = (0, 0) is the untwisted torus with the same cyclic group.

Engine: lean_source_twist is edc.ed.gpu.lean_source_k (representatives on the fly, bitmap rank) with two changes:
per-site coupling arrays for families whose couplings differ (the seam bonds), and a kernel that writes
y = H x - beta y in place, so the Lanczos run below needs two complex vectors (36 sites, S^z = 0, g = 6:
1.5e9 states, about 62 GB on one H100).

Independent references used by `check`:
  * scipy: the full S^z sector without symmetry, with the twist phases put on the bonds that wrap the parallelogram of
    (A1, A2) (a different gauge from the seam), lowest eigenvalue by eigsh (tori up to 24 sites);
  * edc.ed.gpu.GPUKEngine (full orbit table, per-bond couplings, its own Lanczos) on the same seam-gauge model, sector by
    sector.

    python gapcert/twist_torus.py check  --clusters 12,18b,24 [--gpu-ref 18b,24,30] --out FILE
    python gapcert/twist_torus.py run    --cluster 36d --twist 0,1 --sz 1 --K 0,1,2,3 --out FILE.jsonl
    python gapcert/twist_torus.py info   --cluster 36d
"""
import argparse, cmath, json, math, os, sys, time
from fractions import Fraction as Fr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import edc, edc.lattice.clusters as edc_lattices

CLUSTERS = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)),
            '30': ((2, 1), (-2, 4)), '36d': ((6, 0), (2, 2)),
            '36a': ((-2, 3), (4, 0)), '36b': ((3, 0), (-2, 4)), '36c': ((3, 0), (-1, 4))}     # Laeuchli 2011 tori
# 36b fixed 2026-11-26: it was (3,0),(-3,4), which in this 60-degree convention (a2 = (1/2, sqrt3/2)) has the reduced Gram matrix
# (9, 13, -3), the mirror image of 36c (9, 13, +3).  (3,0),(-2,4) has Gram (9, 12, 0), point group C2v, as in bench/sub_host_cache.py.
KNOWN = {'18b': dict(gap=0.284567178), '24': dict(gap=0.207828742), '30': dict(gap=0.1528555364),
         '36d': dict(E0=-15.781555118990687, gap=0.164189902), '36a': dict(E0=-15.787874847, gap=0.144945554),
         '36b': dict(E0=-15.806927756, gap=0.170275671), '36c': dict(E0=-15.814334002, gap=0.184874846)}


# ------------------------------------------------------------------------------------------------ geometry
def _egcd(a, b):
    if b == 0:
        return (a, 1, 0) if a >= 0 else (-a, -1, 0)
    g, x, y = _egcd(b, a % b)
    return g, y, x-(a//b)*y


def seam_basis(A1, A2, t):
    """(B1, B2, g, e, (p, q, r, s)) with B1 = p A1 + q A2, B2 = r A1 + s A2, ps - qr = 1, chi(B1) = 0, g = content of B1."""
    cart = edc_lattices.KINDS['kagome']['cart']
    best = None
    for p in range(-12, 13):
        for q in range(-12, 13):
            if math.gcd(p, q) != 1 or (p*t[0]+q*t[1]) % 2:
                continue
            B1 = (p*A1[0]+q*A2[0], p*A1[1]+q*A2[1])
            g = math.gcd(abs(B1[0]), abs(B1[1]))
            key = (-g, round(float(np.hypot(*(cart @ np.array(B1, float)))), 9), abs(p)+abs(q), p, q)
            if best is None or key < best[0]:
                best = (key, p, q, B1, g)
    _, p, q, B1, g = best
    _, x, y = _egcd(p, q)                      # p x + q y = 1  ->  s = x, r = -y
    r, s = -y, x
    assert p*s-q*r == 1
    B2 = (r*A1[0]+s*A2[0], r*A1[1]+s*A2[1])
    if any(t):
        assert (r*t[0]+s*t[1]) % 2 == 1
    return B1, B2, g, (B1[0]//g, B1[1]//g), (p, q, r, s)


class TwistTorus:
    """Seam-gauge model, cyclic translation group along B1 and the reference-gauge bond list."""

    def __init__(self, name, t):
        A1, A2 = CLUSTERS[name] if isinstance(name, str) else name
        self.name, self.t = name, tuple(int(x) % 2 for x in t)
        cl = self.cl = edc_lattices.LatticeCluster('kagome', A1, A2)
        self.N = cl.N
        self.B1, self.B2, self.g, self.e, self.pqrs = seam_basis(A1, A2, self.t)
        det = Fr(self.B1[0]*self.B2[1]-self.B1[1]*self.B2[0])
        pos = [cl.position(a) for a in range(self.N)]
        vco = lambda P: (Fr(self.B1[0])*P[1]-Fr(self.B1[1])*P[0])/det                  # coefficient of B2
        vs = sorted({vco(P) % 1 for P in pos})
        self.v0 = (vs[-1]+vs[0]+1)/2-1 if len(vs) > 1 else Fr(-1, 2)                       # between the top and bottom rows
        red = [vco(P)-math.floor(vco(P)-self.v0) for P in pos]
        # nearest-neighbour bonds with their (unique) periodic image
        self.bonds = []                                        # (a, b, n1, n2, crossings)
        M = cl.M
        for a, b in cl.bonds(1):
            imgs = []
            for n1 in range(-2, 3):
                for n2 in range(-2, 3):
                    d = (pos[b][0]+n1*M[0, 0]+n2*M[0, 1]-pos[a][0], pos[b][1]+n1*M[1, 0]+n2*M[1, 1]-pos[a][1])
                    if abs(float(np.hypot(*(cl.cart @ np.array([float(d[0]), float(d[1])]))))-0.5) < 1e-9:
                        imgs.append((n1, n2, d))
            assert len(imgs) == 1, (a, b, imgs)
            n1, n2, d = imgs[0]
            cross = math.floor(red[a]+vco(d)-self.v0)
            assert cross in (-1, 0, 1)
            self.bonds.append((a, b, n1, n2, cross))
        assert len(self.bonds) == 2*self.N
        twist = any(self.t)
        self.model = edc.SpinHalfModel(self.N)
        for a, b, n1, n2, cross in self.bonds:
            self.model.zz(a, b, 1.0)
            self.model.exchange(a, b, -1.0 if (twist and cross) else 1.0)
        self.n_seam = sum(1 for *_, c in self.bonds if twist and c)
        # cyclic translations along e
        self.group = []
        for k in range(self.g):
            perm = []
            for a in range(self.N):
                s_, x, y = cl.where(a)
                perm.append(cl.site(s_, x+k*self.e[0], y+k*self.e[1]))
            self.group.append(perm)
        cmap = {(min(a, b), max(a, b)): v for (a, b), v in ((k, tuple(v)) for k, v in self.model.bonds.items())}
        for perm in self.group:
            for (a, b), v in cmap.items():
                assert cmap[(min(perm[a], perm[b]), max(perm[a], perm[b]))] == v, 'translation does not preserve the seam'

    def chars(self, K):
        return [cmath.exp(-2j*math.pi*K*k/self.g) for k in range(self.g)]

    def info(self):
        return dict(cluster=self.name, N=self.N, twist=list(self.t), B1=list(self.B1), B2=list(self.B2), g=self.g,
                    e=list(self.e), v0=str(self.v0), n_seam_bonds=self.n_seam)

    def point_orbit(self):
        """Twist characters reached from self.t by the cluster's point operations (chi -> chi o R^-1 on L/2L)."""
        cl = self.cl; M = cl.M; Mi = np.linalg.inv(M.astype(float))
        out = set()
        for name in cl.point_ops():
            R = cl.ops[name]
            Ri = np.round(np.linalg.inv(R.astype(float))).astype(np.int64)
            C = np.round(Mi @ Ri @ M).astype(np.int64)         # R^-1 in the (A1, A2) basis
            out.add(tuple(int(x) % 2 for x in (np.array(self.t) @ C)))
        return sorted(out)


# ------------------------------------------------------------------------------------------------ reference (CPU)
def scipy_reference(tt, nup, k=1):
    """Lowest eigenvalue(s) of the full S^z sector, twist phases on the bonds that wrap the (A1, A2) parallelogram."""
    import itertools
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    N = tt.N
    states = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)), dtype=np.int64)
    n = len(states)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for a, b, n1, n2, cross in tt.bonds:
        ph = -1.0 if (n1*tt.t[0]+n2*tt.t[1]) % 2 else 1.0
        anti = ((states >> a) ^ (states >> b)) & 1
        diag += 0.25-0.5*anti
        idx = np.flatnonzero(anti)
        tgt = np.searchsorted(states, states[idx] ^ ((1 << a) | (1 << b)))
        rows.append(tgt); cols.append(idx); vals.append(np.full(len(idx), 0.5*ph))
    H = sp.coo_matrix((np.concatenate(vals+[diag]), (np.concatenate(rows+[np.arange(n)]), np.concatenate(cols+[np.arange(n)]))),
                      shape=(n, n)).tocsr()
    if n <= 3000:
        w = np.linalg.eigvalsh(H.toarray())
        return sorted(w)[:k]
    w = eigsh(H, k=k, which='SA', tol=1e-13, return_eigenvectors=False)
    return sorted(w)


# ------------------------------------------------------------------------------------------------ GPU engine
def lean_source_twist(g, chars, real=False):
    """edc.ed.gpu.lean_source_k with per-site coupling arrays and the in-place kernel mv_lean2: y = H x - beta y."""
    L, LA = g.L, g.LA
    T = 'unsigned int' if L <= 32 else 'unsigned long long'
    POP = '__popc' if L <= 32 else '__popcll'
    FFS = '__ffs' if L <= 32 else '__ffsll'
    G = g.group
    low = g.c((1 << LA)-1)
    one = [abs(complex(c)-1) < 1e-9 for c in chars]
    o = ['#include <cupy/complex.cuh>', f'typedef {T} st_t;',
         f'__device__ const double CHR[{len(G)}] = {{{", ".join(repr(complex(c).real) for c in chars)}}};',
         f'__device__ const double CHI[{len(G)}] = {{{", ".join(repr(complex(c).imag) for c in chars)}}};']
    if real:
        o = [line for line in o if not line.startswith('#include <cupy/complex.cuh>') and not line.startswith('__device__ const double CHI[')]
    for gi, perm in enumerate(G):
        o.append(f'__device__ __forceinline__ st_t G{gi}(st_t s) {{ return {g.apply_expr(perm, "s")}; }}')
    mins = ' '.join(f'{{ st_t r = G{gi}(t); if (r < m) {{ m = r; st = 1; gm = {gi}; }} else if (r == m) st++; }}'
                    for gi in range(1, len(G)))
    o.append(f'__device__ __forceinline__ st_t rep_of(st_t t, int* stab, int* gmin) {{ st_t m = t; int st = 1, gm = 0; {mins} *stab = st; *gmin = gm; return m; }}')
    tests = ' '.join(f'{{ st_t r = G{gi}(s); if (r < s) return 0; if (r == s) {{ st++; {"" if one[gi] else "bad = 1;"} }} }}'
                     for gi in range(1, len(G)))
    o.append(f'__device__ __forceinline__ int stab_if_rep(st_t s) {{ int st = 1, bad = 0; {tests} return bad ? 0 : st; }}')
    o.append('__device__ __forceinline__ st_t state_of(long long i, const long long* JA, const st_t* LOWS, const long long* OFF) {')
    o.append(f'  int lo = 0, hi = {1 << (L-LA)} - 1;')
    o.append('  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (JA[mid] <= i) lo = mid; else hi = mid - 1; }')
    o.append(f'  int p = {g.nup} - {POP}((st_t)lo); return ((st_t)lo << {LA}) | LOWS[OFF[p] + (i - JA[lo])]; }}')
    o.append('extern "C" __global__ void rep_bits(unsigned long long* bits, const long long* JA, const st_t* LOWS, const long long* OFF, long long n) {')
    o.append('  long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long i0 = w * 64; if (i0 >= n) return;')
    o.append('  unsigned long long word = 0; for (int b = 0; b < 64 && i0 + b < n; b++) if (stab_if_rep(state_of(i0 + b, JA, LOWS, OFF))) word |= 1ull << b;')
    o.append('  bits[w] = word; }')
    o.append('extern "C" __global__ void word_counts(const unsigned long long* bits, unsigned int* cnt, long long nw) {')
    o.append('  long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (w < nw) cnt[w] = __popcll(bits[w]); }')
    o.append('extern "C" __global__ void make_reps(const unsigned long long* bits, const unsigned int* rank, st_t* ST, const long long* JA, const st_t* LOWS, const long long* OFF, long long nw, long long n) {')
    o.append('  long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (w >= nw) return; unsigned long long word = bits[w]; long long k = rank[w];')
    o.append('  while (word) { int b = __ffsll(word) - 1; word &= word - 1; ST[k++] = state_of(w * 64 + b, JA, LOWS, OFF); } }')
    body, dconst = [], 0.0
    for fi, f in enumerate(g.fams):
        ff = {a: v for a, v in f.items() if a != '_meta'}
        meta = f['_meta']
        flip = [0]*L; cxy = [0.0]*L; wz = [0.0]*L
        for a, (b, jxy, jz) in ff.items():
            flip[a] = (1 << a) | (1 << b); cxy[a] = jxy/2; wz[a] = jz/4; dconst += jz/4
        o.append(f'__device__ const st_t FLIP{fi}[{L}] = {{{", ".join(g.c(v) for v in flip)}}};')
        o.append(f'__device__ const double CXY{fi}[{L}] = {{{", ".join(repr(float(v)) for v in cxy)}}};')
        o.append(f'__device__ const double WZ{fi}[{L}] = {{{", ".join(repr(float(v)) for v in wz)}}};')
        body.append(f'{{ st_t u = {g.u_expr(ff)};')
        if meta['mz']:
            if meta['wz'] is not None:
                body.append(f'd -= {2*meta["wz"]!r} * (double){POP}(u & {g.c(meta["mz"])});')
            else:
                body.append(f'{{ st_t z = u & {g.c(meta["mz"])}; while (z) {{ int a = {FFS}(z) - 1; z &= z - 1; d -= 2.0 * WZ{fi}[a]; }} }}')
        if meta['mxy']:
            cexpr = repr(meta['cxy']) if meta['cxy'] is not None else f'CXY{fi}[a]'
            body.append(f'{{ st_t fl = u & {g.c(meta["mxy"])}; while (fl) {{ int a = {FFS}(fl) - 1; fl &= fl - 1; '
                        f'st_t t = s ^ FLIP{fi}[a]; int sj, gm; st_t r = rep_of(t, &sj, &gm); '
                        f'long long f = (long long)JA[r >> {LA}] + JB[r & {low}]; long long wd = f >> 6; unsigned long long bw = BITS[wd]; '
                        f'if (!((bw >> (f & 63)) & 1ull)) continue; '
                        f'long long j = (long long)RANK[wd] + __popcll(bw & ((1ull << (f & 63)) - 1)); '
                        f'acc += {cexpr} * sqrt((double)sj) * complex<double>(CHR[gm], CHI[gm]) * x[j]; }} }}')
        body.append('}')
    o.append('extern "C" __global__ void mv_lean2(const complex<double>* __restrict__ x, complex<double>* y, double beta, '
             'const st_t* __restrict__ ST, const long long* __restrict__ JA, const unsigned int* __restrict__ JB, '
             'const unsigned long long* __restrict__ BITS, const unsigned int* __restrict__ RANK, long long n) {')
    o.append('  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;')
    o.append(f'  st_t s = ST[i]; double d = {float(dconst)!r}; complex<double> acc(0.0, 0.0);')
    o += ['  '+b for b in body]
    o.append('  y[i] = d * x[i] + acc / sqrt((double)stab_if_rep(s)) - beta * y[i]; }')
    src = '\n'.join(o)+'\n'
    if real:
        src = src.replace('complex<double>(CHR[gm], CHI[gm])', 'CHR[gm]')
        src = src.replace('const complex<double>* __restrict__ x, complex<double>* y', 'const double* __restrict__ x, double* y')
        src = src.replace('complex<double> acc(0.0, 0.0)', 'double acc = 0.0')
    return src


def select_real(tt, chars, real='auto'):
    """Select real arithmetic only for real characters and seam-gauge couplings."""
    if real not in ('auto', 'on', 'off'):
        raise ValueError("real must be 'auto', 'on', or 'off'")
    eligible = (isinstance(tt, TwistTorus) and
                all(abs(complex(c).imag) < 1e-12 for c in chars) and
                all(complex(c).imag == 0 for values in tt.model.bonds.values() for c in values))
    if real == 'on' and not eligible:
        raise ValueError('real arithmetic requires real characters and couplings')
    return eligible and real != 'off'


class TwistEngine:
    """Lean any-momentum engine for one (S^z, K) sector of a TwistTorus; two-vector Lanczos."""

    def __init__(self, tt, nup, K, block=256, real='auto'):
        import cupy as cp
        import edc.ed.gpu as edc_gpu
        self.cp = cp
        t0 = time.perf_counter()
        chars = tt.chars(K)
        self.real = select_real(tt, chars, real)
        g = edc.Gen(tt.model, nup, tt.group, 1, 'static'); g.source()
        L = tt.N
        lows, off, ja, jb, full = edc_gpu.lin_tables(L, nup)
        st_np = np.uint32 if L <= 32 else np.uint64
        self.src = lean_source_twist(g, chars, real=self.real)
        mod = cp.RawModule(code=self.src, options=('-std=c++17',))
        self.kern = mod.get_function('mv_lean2')
        JA, LOWS, OFF = cp.asarray(ja), cp.asarray(lows.astype(st_np)), cp.asarray(off)
        self.JA, self.JB = JA, cp.asarray(jb)
        nw = (full+63)//64
        self.BITS = cp.empty(nw, cp.uint64)
        mod.get_function('rep_bits')(((nw+block-1)//block,), (block,), (self.BITS, JA, LOWS, OFF, np.int64(full)))
        cnt = cp.empty(nw, cp.uint32)
        mod.get_function('word_counts')(((nw+block-1)//block,), (block,), (self.BITS, cnt, np.int64(nw)))
        incl = cp.cumsum(cnt, dtype=cp.uint64)
        self.dim = n = int(incl[-1])
        assert n < 2**32
        self.RANK = (incl-cnt).astype(cp.uint32); del incl, cnt
        self.ST = cp.empty(max(n, 1), st_np)
        mod.get_function('make_reps')(((nw+block-1)//block,), (block,), (self.BITS, self.RANK, self.ST, JA, LOWS, OFF, np.int64(nw), np.int64(n)))
        del LOWS, OFF
        cp.cuda.Stream.null.synchronize(); cp.get_default_memory_pool().free_all_blocks()
        self.setup_seconds = time.perf_counter()-t0
        self.block, self.grid = block, (max(n, 1)+block-1)//block
        self.full_dim = full
        self.table_gib = sum(a.nbytes for a in (self.ST, self.JA, self.JB, self.BITS, self.RANK))/2**30

    def apply(self, x, y, beta=0.0):
        """y <- H x - beta y."""
        self.kern((self.grid,), (self.block,), (x, y, np.float64(beta), self.ST, self.JA, self.JB, self.BITS, self.RANK, np.int64(self.dim)))
        return y

    def dense(self):
        cp = self.cp
        n = self.dim
        dtype = cp.float64 if self.real else cp.complex128
        H = cp.empty((n, n), dtype); x = cp.zeros(n, dtype); y = cp.zeros(n, dtype)
        for c in range(n):
            x[:] = 0; x[c] = 1; self.apply(x, y, 0.0); H[:, c] = y
        Hh = cp.asnumpy(H)
        herm = float(np.abs(Hh-Hh.conj().T).max())
        return np.linalg.eigvalsh((Hh+Hh.conj().T)/2), herm

    def _lanczos_start(self, seed):
        """Allocate the same kernels and starting vectors for a run or replay."""
        cp = self.cp
        import edc.ed.gpu as edc_gpu
        n = self.dim
        if self.real:
            # Each block writes updated u and reduces its squared norm; the small
            # partials array is then reduced by CuPy, never a length-n temporary.
            fused = cp.RawKernel(r'''
            extern "C" __global__ void tw_real_axpy_norm(
                    double* u, const double* v, double a, double* partial, long long n) {
                __shared__ double sums[256];
                long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                double w = 0.0;
                if (i < n) { w = u[i] - a * v[i]; u[i] = w; }
                sums[threadIdx.x] = w * w;
                __syncthreads();
                for (int step = 128; step; step >>= 1) {
                    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
                    __syncthreads();
                }
                if (threadIdx.x == 0) partial[blockIdx.x] = sums[0];
            }''', 'tw_real_axpy_norm')
            partial = cp.empty((n+255)//256, cp.float64)
        else:
            axpy = cp.ElementwiseKernel('complex128 v, float64 a', 'complex128 w', 'w = w - a * v', 'tw_axpy')
        rs = cp.random.RandomState(seed)
        v = cp.empty(n, cp.float64 if self.real else cp.complex128)
        ch = 1 << 26
        for i in range(0, n, ch):
            j = min(n, i+ch)
            if self.real:
                v[i:j] = rs.standard_normal(j-i)
            else:
                v[i:j] = rs.standard_normal(j-i)+1j*rs.standard_normal(j-i)
        # real dot through cupy.cublas.dot in chunks of 2^30 (as edc.ed.gpu._dotc does for complex vectors): cp.dot allocated a
        # product temporary (whole vector: pool 47.2 GiB, a test run; per 2^30 chunk via edc.ed.gpu._ddot: 43.9 GiB, a test run)
        # and a ReductionKernel took 1.2 s per call
        def rdot(x, y, C=1 << 30):
            from cupy import cublas
            return sum(float(cublas.dot(x[i:i+C], y[i:i+C])) for i in range(0, x.size, C))
        norm2 = float(rdot(v, v)) if self.real else edc_gpu._dotc(v, v).real
        v *= 1.0/math.sqrt(norm2)
        u = cp.zeros(n, cp.float64 if self.real else cp.complex128)
        return v, u, rdot, (fused, partial) if self.real else axpy

    def lowest(self, nev=2, tol=1e-12, maxit=2000, seed=7, stable=3, dense_below=2000):
        """Lowest nev distinct levels; returns dict (energies, iterations, seconds, converged)."""
        cp = self.cp
        import edc.ed.gpu as edc_gpu
        from scipy.linalg import eigvalsh_tridiagonal
        n = self.dim
        vectors = 'float64' if self.real else 'complex128'
        vector_bytes = n * (8 if self.real else 16)
        if n == 0:
            return dict(energies=[], iterations=0, seconds=0.0, converged=True, method='empty',
                        vectors=vectors, vector_bytes=vector_bytes)
        t0 = time.perf_counter()
        if n <= dense_below:
            w, herm = self.dense()
            out = []
            for e in w:
                if not out or abs(e-out[-1]) > 1e-9*max(1.0, abs(e)):
                    out.append(float(e))
                if len(out) == nev:
                    break
            return dict(energies=out, iterations=n, seconds=time.perf_counter()-t0, converged=True, method='dense',
                        hermiticity=herm, vectors=vectors, vector_bytes=vector_bytes)
        v, u, rdot, update = self._lanczos_start(seed)
        if self.real:
            fused, partial = update
        else:
            axpy = update
        A, B = [], []; bprev = 0.0; e_old = None; hits = 0; converged = False
        cp.cuda.Stream.null.synchronize(); tl = time.perf_counter()
        for it in range(1, maxit+1):
            self.apply(v, u, bprev)                         # u = H v - beta_{k-1} v_{k-1}
            if self.real:
                al = float(rdot(v, u))
                fused(((n+255)//256,), (256,), (u, v, np.float64(al), partial, np.int64(n)))
                be = math.sqrt(float(cp.sum(partial)))
            else:
                al = float(edc_gpu._dotc(v, u).real)
                axpy(v, al, u)
                be = math.sqrt(float(edc_gpu._dotc(u, u).real))
            A.append(al); B.append(be)
            if nev == 1:
                e = [float(eigvalsh_tridiagonal(np.array(A), np.array(B[:-1]), select='i', select_range=(0, 0))[0])] if it > 1 else [al]
            else:
                e = edc_gpu._lowest_distinct(A, B, nev)
            ok = (e_old is not None and len(e) == nev and len(e_old) == nev and
                  all(abs(a-b) < tol*max(1.0, abs(a)) for a, b in zip(e, e_old)))
            hits = hits+1 if ok else 0
            if hits >= stable or be < 1e-12 or it >= n:
                converged = hits >= stable or be < 1e-12
                break
            e_old = e
            u *= 1.0/be
            bprev = be
            v, u = u, v
        cp.cuda.Stream.null.synchronize()
        return dict(energies=e, iterations=it, seconds=time.perf_counter()-t0, lanczos_seconds=time.perf_counter()-tl,
                    converged=converged, method='lanczos2', A=A, B=B, seed=seed,
                    vectors=vectors, vector_bytes=vector_bytes)

    def true_residuals(self, r, levels=(0, 1), host=None):
        """Replay a Lanczos run, one Ritz vector at a time, and measure its true residual.

        The relative replay check uses max(1, abs(recorded), abs(replayed))
        as the scale for each coefficient. Dense and empty results have no replay.
        """
        import edc.ed.gpu as edc_gpu
        from scipy.linalg import eigh_tridiagonal
        cp = self.cp
        t0 = time.perf_counter()
        if r.get('method') != 'lanczos2':
            raise ValueError('true residuals require a lanczos2 result with A, B and seed')
        A, B = r['A'], r['B']
        m = r['iterations']
        if not m or len(A) != m or len(B) != m:
            raise ValueError('inconsistent Lanczos coefficient lengths')
        levels = list(levels)
        if any(not isinstance(k, (int, np.integer)) or k < 0 or k >= len(r['energies']) for k in levels):
            raise ValueError('requested level was not reported by lowest')
        if host not in (None, True, False):
            raise ValueError('host must be None, True or False')
        # Match the distinct-level selection and its truncation window exactly.
        distinct = edc_gpu._lowest_distinct(A, B, len(r['energies']))
        if len(distinct) != len(r['energies']):
            raise ValueError('reported levels do not match the tridiagonal')
        w, U = eigh_tridiagonal(np.asarray(A), np.asarray(B[:-1]))
        indices = []
        for j, e in enumerate(w):
            if not indices or abs(e-w[indices[-1]]) > 1e-9*max(1.0, abs(e)):
                indices.append(j)
            if len(indices) == len(distinct):
                break
        if any(abs(w[j]-e) > 1e-9*max(1.0, abs(e)) for j, e in zip(indices, distinct)):
            raise ValueError('could not map reported distinct levels to Ritz vectors')
        if any(abs(a-b) > 1e-9*max(1.0, abs(a)) for a, b in zip(distinct, r['energies'])):
            raise ValueError('reported energies do not match the tridiagonal')

        n = self.dim
        dtype = cp.float64 if self.real else cp.complex128
        npdtype = np.float64 if self.real else np.complex128
        vector_bytes = n*np.dtype(npdtype).itemsize
        # Release cached blocks before measuring truly available memory. Allow for
        # RNG chunks, the real reduction partials, kernels and allocator overhead.
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        free_bytes, _ = cp.cuda.runtime.memGetInfo()
        if host is None:
            host = free_bytes < 3*vector_bytes + 3*2**30
        host = bool(host)
        accum = cp.ElementwiseKernel('T v, float64 c', 'T p', 'p = p + c * v', 'tw_ritz_accum')
        subtract = cp.ElementwiseKernel('T x, float64 a', 'T y', 'y = y - a * x', 'tw_residual_subtract')
        max_diff = 0.0
        identical = True
        energies, residuals = [], []
        chunk = 1 << 20
        for level in levels:
            v, u, rdot, update = self._lanczos_start(r['seed'])
            if self.real:
                fused, partial = update
            else:
                axpy = update
            if host:
                # host accumulation: the whole v_j to a pinned staging vector in one copy, then psi += c v_j in place on
                # eight threads over slices (numpy releases the GIL; no temporaries)
                from concurrent.futures import ThreadPoolExecutor
                pinned = cp.cuda.alloc_pinned_memory(vector_bytes)
                psi_host = np.frombuffer(pinned, dtype=npdtype, count=n)
                psi_host.fill(0)
                copy_pinned = cp.cuda.alloc_pinned_memory(vector_bytes)
                copy_host = np.frombuffer(copy_pinned, dtype=npdtype, count=n)
                pool = ThreadPoolExecutor(8); cuts = np.linspace(0, n, 9).astype(np.int64)
                def acc_slice(t, c):
                    a, b = int(cuts[t]), int(cuts[t+1])
                    np.multiply(copy_host[a:b], c, out=copy_host[a:b]); np.add(psi_host[a:b], copy_host[a:b], out=psi_host[a:b])
            else:
                psi = cp.zeros(n, dtype)
            bprev = 0.0
            for j in range(m):
                coefficient = float(U[j, indices[level]])
                if host:
                    v.get(out=copy_host)
                    list(pool.map(lambda t: acc_slice(t, coefficient), range(8)))
                else:
                    accum(v, coefficient, psi)
                self.apply(v, u, bprev)
                if self.real:
                    al = float(rdot(v, u))
                    fused(((n+255)//256,), (256,), (u, v, np.float64(al), partial, np.int64(n)))
                    be = math.sqrt(float(cp.sum(partial)))
                else:
                    al = float(edc_gpu._dotc(v, u).real)
                    axpy(v, al, u)
                    be = math.sqrt(float(edc_gpu._dotc(u, u).real))
                for actual, recorded in ((al, A[j]), (be, B[j])):
                    diff = abs(actual-recorded)
                    max_diff = max(max_diff, diff)
                    if not math.isfinite(diff) or diff > 1e-12*max(1.0, abs(actual), abs(recorded)):
                        identical = False
                if j+1 < m:
                    if be == 0:
                        raise ValueError('Lanczos replay broke down before the recorded final iteration')
                    u *= 1.0/be
                    bprev = be
                    v, u = u, v
            del v, u, update
            if self.real:
                del fused, partial
            else:
                del axpy
            if host:
                cp.get_default_memory_pool().free_all_blocks()
                psi = cp.empty(n, dtype)
                for i in range(0, n, chunk):
                    stop = min(n, i+chunk)
                    psi[i:stop].set(psi_host[i:stop])
                cp.cuda.Stream.null.synchronize()
                pool.shutdown(); del psi_host, pinned, copy_host, copy_pinned
            dot = rdot if self.real else edc_gpu._dotc
            norm2 = float(dot(psi, psi).real)
            if not math.isfinite(norm2) or norm2 <= 0:
                raise ValueError('replayed Ritz vector has invalid norm')
            psi *= 1.0/math.sqrt(norm2)
            y = cp.zeros(n, dtype)
            self.apply(psi, y, 0.0)
            energy = float(dot(psi, y).real)
            subtract(psi, energy, y)
            residual = math.sqrt(max(0.0, float(dot(y, y).real)))
            energies.append(energy); residuals.append(residual)
            del psi, y
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
        return dict(levels=levels, energies_rayleigh=energies, true_residuals=residuals,
                    replay_max_diff=max_diff, replay_identical=identical, host=host,
                    seconds=time.perf_counter()-t0)


def free_gpu():
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()


# ------------------------------------------------------------------------------------------------ general angles
class UniformTwist:
    """Twist theta = (theta1, theta2) (radians, around A1 and A2) in the uniform gauge: every bond a -> b carries
    exp(i phi_ab) on S^+_a S^-_b with phi_ab = theta . (M^-1 d_ab), d_ab its displacement; H commutes with all Nc
    translations (momentum k of the cluster) and is complex for theta not in {0, pi}^2."""

    def __init__(self, name, theta):
        A1, A2 = CLUSTERS[name] if isinstance(name, str) else name
        self.name, self.theta = name, (float(theta[0]), float(theta[1]))
        base = TwistTorus(name, (0, 0))                   # bonds with their periodic images (reference gauge data)
        self.cl, self.N, self.bonds = base.cl, base.N, base.bonds
        cl = self.cl; Mi = np.linalg.inv(cl.M.astype(float))
        pos = [cl.position(a) for a in range(self.N)]
        self.phi = {}
        for a, b, n1, n2, _ in self.bonds:
            d = np.array([float(pos[b][0]+n1*cl.M[0, 0]+n2*cl.M[0, 1]-pos[a][0]),
                          float(pos[b][1]+n1*cl.M[1, 0]+n2*cl.M[1, 1]-pos[a][1])])
            w = Mi @ d                                            # fractional windings along (A1, A2)
            ph = self.theta[0]*w[0]+self.theta[1]*w[1]
            self.phi[(a, b)] = ph; self.phi[(b, a)] = -ph
        self.model = edc.SpinHalfModel(self.N)
        for a, b, *_ in self.bonds:
            self.model.heisenberg(a, b, 1.0)
        self.ks = cl.momenta()

    def group(self, k):
        perms, chars, _ = self.cl.group(k, 'X0', ops=['E'])
        return perms, chars

    def info(self):
        return dict(cluster=self.name, N=self.N, theta=list(self.theta), Nc=self.cl.Nc, gauge='uniform')


def lean_source_uniform(g, chars, phi):
    """lean_source_twist with a complex, direction-dependent exchange: <s|H|s^flip> = (J/2) exp(+i phi_ab) when s has a
    up and b down, exp(-i phi_ab) otherwise (a = the family's first member)."""
    src = lean_source_twist(g, chars)
    L = g.L
    extra = []
    for fi, f in enumerate(g.fams):
        ff = {a: v for a, v in f.items() if a != '_meta'}
        pr = [0.0]*L; pi_ = [0.0]*L
        for a, (b, jxy, jz) in ff.items():
            pr[a] = math.cos(phi[(a, b)]); pi_[a] = math.sin(phi[(a, b)])
        extra.append(f'__device__ const double PHR{fi}[{L}] = {{{", ".join(repr(v) for v in pr)}}};')
        extra.append(f'__device__ const double PHI{fi}[{L}] = {{{", ".join(repr(v) for v in pi_)}}};')
    # the flip loops sit in the kernel body in family order: patch the fi-th family's accumulation line
    body_start = src.index('extern "C" __global__ void mv_lean2')
    pre, body = src[:body_start], src[body_start:]
    parts = body.split('{ st_t u = ')
    assert len(parts) == len(g.fams)+1
    for fi, f in enumerate(g.fams):
        meta = f['_meta']
        cexpr = repr(meta['cxy']) if meta['cxy'] is not None else f'CXY{fi}[a]'
        old = f'acc += {cexpr} * sqrt((double)sj) * complex<double>(CHR[gm], CHI[gm]) * x[j];'
        new = (f'complex<double> ph = ((s >> a) & 1) ? complex<double>(PHR{fi}[a], PHI{fi}[a]) : complex<double>(PHR{fi}[a], -PHI{fi}[a]); '
               f'acc += {cexpr} * ph * sqrt((double)sj) * complex<double>(CHR[gm], CHI[gm]) * x[j];')
        if meta['mxy']:
            assert parts[fi+1].count(old) == 1, fi
            parts[fi+1] = parts[fi+1].replace(old, new)
    return pre+'\n'.join(extra)+'\n'+'{ st_t u = '.join(parts)


class UniformEngine(TwistEngine):
    """TwistEngine for a UniformTwist sector (S^z = nup - N/2, momentum k)."""

    def __init__(self, ut, nup, k, block=256):
        import cupy as cp
        import edc.ed.gpu as edc_gpu
        self.cp = cp
        t0 = time.perf_counter()
        perms, chars = ut.group(k)
        g = edc.Gen(ut.model, nup, perms, 1, 'static'); g.source()
        L = ut.N
        lows, off, ja, jb, full = edc_gpu.lin_tables(L, nup)
        st_np = np.uint32 if L <= 32 else np.uint64
        self.real = False
        self.src = lean_source_uniform(g, chars, ut.phi)
        mod = cp.RawModule(code=self.src, options=('-std=c++17',))
        self.kern = mod.get_function('mv_lean2')
        JA, LOWS, OFF = cp.asarray(ja), cp.asarray(lows.astype(st_np)), cp.asarray(off)
        self.JA, self.JB = JA, cp.asarray(jb)
        nw = (full+63)//64
        self.BITS = cp.empty(nw, cp.uint64)
        mod.get_function('rep_bits')(((nw+block-1)//block,), (block,), (self.BITS, JA, LOWS, OFF, np.int64(full)))
        cnt = cp.empty(nw, cp.uint32)
        mod.get_function('word_counts')(((nw+block-1)//block,), (block,), (self.BITS, cnt, np.int64(nw)))
        incl = cp.cumsum(cnt, dtype=cp.uint64)
        self.dim = n = int(incl[-1])
        assert n < 2**32
        self.RANK = (incl-cnt).astype(cp.uint32); del incl, cnt
        self.ST = cp.empty(max(n, 1), st_np)
        mod.get_function('make_reps')(((nw+block-1)//block,), (block,), (self.BITS, self.RANK, self.ST, JA, LOWS, OFF, np.int64(nw), np.int64(n)))
        del LOWS, OFF
        cp.cuda.Stream.null.synchronize(); cp.get_default_memory_pool().free_all_blocks()
        self.setup_seconds = time.perf_counter()-t0
        self.block, self.grid = block, (max(n, 1)+block-1)//block
        self.full_dim = full
        self.table_gib = sum(a.nbytes for a in (self.ST, self.JA, self.JB, self.BITS, self.RANK))/2**30


def scipy_reference_theta(ut, nup, k=1):
    """Full S^z sector, no symmetry, phases theta . n on the bonds that wrap the (A1, A2) parallelogram (reference gauge)."""
    import itertools
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    N = ut.N
    states = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)), dtype=np.int64)
    n = len(states)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for a, b, n1, n2, _ in ut.bonds:
        ph = cmath.exp(1j*(ut.theta[0]*n1+ut.theta[1]*n2))
        anti = ((states >> a) ^ (states >> b)) & 1
        diag += 0.25-0.5*anti
        idx = np.flatnonzero(anti)
        aup = (states[idx] >> a) & 1                          # source has a up -> target has a down: S^-_a S^+_b, phase conj
        tgt = np.searchsorted(states, states[idx] ^ ((1 << a) | (1 << b)))
        rows.append(tgt); cols.append(idx); vals.append(np.where(aup == 0, 0.5*ph, 0.5*np.conj(ph)))
    H = sp.coo_matrix((np.concatenate(vals+[diag.astype(complex)]), (np.concatenate(rows+[np.arange(n)]), np.concatenate(cols+[np.arange(n)]))),
                      shape=(n, n)).tocsr()
    herm = abs(H-H.getH()).max() if n < 5000 else None
    if n <= 3000:
        return sorted(np.linalg.eigvalsh(H.toarray()))[:k]
    return sorted(eigsh(H, k=k, which='SA', tol=1e-13, return_eigenvectors=False))


def kpoint_twists(name):
    """Nonzero twists theta in (2 pi / 3) Z^2 (mod 2 pi, A-basis) fixed by the cluster's C3 rotation (R2), if any."""
    cl = TwistTorus(name, (0, 0)).cl; M = cl.M
    if 'R2' not in cl.point_ops():
        return []
    R = cl.ops['R2']; Ri = np.round(np.linalg.inv(R.astype(float))).astype(np.int64)
    C = np.round(np.linalg.inv(M.astype(float)) @ Ri @ M).astype(np.int64)
    out = []
    for a in range(3):
        for b in range(3):
            if (a, b) == (0, 0):
                continue
            t = np.array([a, b]); tp = C.T @ t
            if all((tp-t) % 3 == 0):
                out.append((a, b))
    return out


def cmd_uinfo(a):
    for name in a.clusters.split(','):
        print(json.dumps(dict(cluster=name, kpoint_twists_in_units_of_2pi_over_3=kpoint_twists(name))))


def cmd_urun(a):
    th = [eval(x, {'pi': math.pi}) for x in a.theta.split(',')]
    ut = UniformTwist(a.cluster, th)
    print(json.dumps(ut.info()), flush=True)
    ks = ut.ks if a.k == 'all' else [ut.ks[int(i)] for i in a.k.split(',')]
    import cupy as cp
    for dsz in [int(s) for s in a.sz.split(',')]:
        nup = ut.N//2+dsz
        for ki, k in enumerate(ut.ks):
            if k not in ks:
                continue
            eng = UniformEngine(ut, nup, k)
            r = eng.lowest(nev=a.nev)
            row = dict(ut.info(), Sz=dsz, k_index=ki, k=list(k), dim=eng.dim, setup_s=round(eng.setup_seconds, 2),
                       pool_gib=round(cp.get_default_memory_pool().total_bytes()/2**30, 3),
                       **{kk: v for kk, v in r.items() if kk not in ('A', 'B')})
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, 'a') as fh:
                    fh.write(json.dumps(dict(row, A=r.get('A'), B=r.get('B')))+'\n')
            del eng; free_gpu()


def cmd_ucheck(a):
    """Uniform gauge (all translations, complex H): (1) vs scipy at generic and pi twists (12, 18b, 24);
    (2) at pi twists vs the seam-gauge lean2 minima of check.json (30)."""
    worst = 0.0; report = []
    seam = {}
    if a.seam and os.path.exists(a.seam):
        for r in json.load(open(a.seam))['rows']:
            if r.get('E_lean2') is not None and 'K' in r:
                key = (r['cluster'], tuple(r['twist']), r['Sz'])
                seam[key] = min(seam.get(key, 1e9), r['E_lean2'])
    thetas = [(0.7, -1.3), (2.1, 0.4), (math.pi, 0.0), (0.0, math.pi), (math.pi, math.pi)]
    for name in a.clusters.split(','):
        for th in thetas:
            ut = UniformTwist(name, th)
            for dsz in (0, 1):
                nup = ut.N//2+dsz
                es = []
                for k in ut.ks:
                    eng = UniformEngine(ut, nup, k)
                    r = eng.lowest(nev=1, tol=1e-13)
                    if r['energies']:
                        es.append((r['energies'][0], r['vector_bytes']))
                    del eng; free_gpu()
                e_gpu, vector_bytes = min(es)
                row = dict(cluster=name, theta=list(th), Sz=dsz, E_uniform=e_gpu,
                           vectors='complex128', vector_bytes=vector_bytes)
                tbits = tuple(int(round(x/math.pi)) % 2 for x in th) if all(abs(x/math.pi-round(x/math.pi)) < 1e-12 for x in th) else None
                if name in a.scipy.split(','):
                    e_ref = float(scipy_reference_theta(ut, nup)[0]); row['E_scipy'] = e_ref; row['diff_scipy'] = e_gpu-e_ref
                    worst = max(worst, abs(e_gpu-e_ref))
                if tbits and (name, tbits, dsz) in seam:
                    row['E_seam'] = seam[(name, tbits, dsz)]; row['diff_seam'] = e_gpu-row['E_seam']
                    worst = max(worst, abs(row['diff_seam']))
                print(json.dumps(row), flush=True); report.append(row)
    print(json.dumps(dict(max_abs=worst)), flush=True)
    if a.out:
        json.dump(dict(rows=report, max_abs=worst), open(a.out, 'w'), indent=1)
    if worst > 1e-8:
        print('CHECK FAILED', flush=True); sys.exit(3)
    print('CHECK PASSED', flush=True)


# ------------------------------------------------------------------------------------------------ drivers
def sector_rows(tt, nups, Ks, nev, out, extra=None, real='auto', residual=False):
    import cupy as cp
    rows = []
    for nup in nups:
        for K in Ks:
            eng = TwistEngine(tt, nup, K, real=real)
            r = eng.lowest(nev=nev, **({'dense_below': 0} if residual else {}))
            if residual:
                if r['method'] == 'empty':
                    rr = dict(true_residuals=[], energies_rayleigh=[], replay_identical=True,
                              replay_max_diff=0.0, seconds=0.0, host=None)
                else:
                    rr = eng.true_residuals(r, levels=range(min(2, len(r['energies']))))
            peak = cp.get_default_memory_pool().total_bytes()/2**30
            row = dict(tt.info(), Sz=nup-tt.N/2, nup=nup, K=K, dim=eng.dim, setup_s=round(eng.setup_seconds, 2),
                       table_gib=round(eng.table_gib, 3), pool_gib=round(peak, 3),
                       **{k: v for k, v in r.items() if k not in ('A', 'B')})
            if residual:
                row.update(true_residuals=rr['true_residuals'], energies_rayleigh=rr['energies_rayleigh'],
                           replay_identical=rr['replay_identical'], replay_max_diff=rr['replay_max_diff'],
                           residual_seconds=rr['seconds'], residual_host=rr['host'])
            if extra:
                row.update(extra)
            print(json.dumps({k: v for k, v in row.items()}), flush=True)
            if out:
                with open(out, 'a') as fh:
                    fh.write(json.dumps(dict(row, A=r.get('A'), B=r.get('B')))+'\n')
            rows.append(row)
            del eng; free_gpu()
    return rows


def cmd_info(a):
    for name in a.clusters.split(','):
        for t in ((0, 0), (1, 0), (0, 1), (1, 1)):
            tt = TwistTorus(name, t)
            print(json.dumps(dict(tt.info(), point_orbit=tt.point_orbit())))


def cmd_run(a):
    if a.residual and a.nev < 2:
        raise ValueError('--residual 1 requires --nev >= 2')
    tt = TwistTorus(a.cluster, [int(x) for x in a.twist.split(',')])
    print(json.dumps(dict(tt.info(), point_orbit=tt.point_orbit())), flush=True)
    nups = [tt.N//2+int(s) for s in a.sz.split(',')]
    Ks = [int(k) for k in a.K.split(',')] if a.K != 'all' else list(range(tt.g))
    sector_rows(tt, nups, Ks, a.nev, a.out, real=a.real, residual=bool(a.residual))


def cmd_check(a):
    """(1) lean2 global minima vs scipy (other gauge, no symmetry); (2) lean2 per sector vs edc.ed.gpu.GPUKEngine."""
    import edc.ed.gpu as edc_gpu
    report = []
    worst = 0.0
    real_worst = 0.0
    comparison_failed = False
    for name in a.clusters.split(','):
        for t in ((0, 0), (1, 0), (0, 1), (1, 1)):
            tt = TwistTorus(name, t)
            for dsz in (0, 1):
                nup = tt.N//2+dsz
                mins = []
                for K in range(tt.g):
                    eng = TwistEngine(tt, nup, K)
                    r = eng.lowest(nev=1, tol=1e-13)
                    if r['energies']:
                        mins.append((r['energies'][0], K, r['vectors'], r['vector_bytes']))
                    del eng; free_gpu()
                    if select_real(tt, tt.chars(K)):
                        results = []
                        for mode in ('on', 'off'):
                            eng = TwistEngine(tt, nup, K, real=mode)
                            result = eng.lowest(nev=2, tol=1e-13)
                            dim = eng.dim
                            results.append(result)
                            del eng; free_gpu()
                        rr, rc = results
                        diffs = [abs(x-y)/max(1e-300, abs(x), abs(y))
                                 for x, y in zip(rr['energies'], rc['energies'])]
                        matches = (rr['converged'] and rc['converged'] and
                                   len(rr['energies']) == len(rc['energies']) and
                                   (len(rr['energies']) == 2 or dim < 2) and
                                   all(d <= 1e-10 for d in diffs))
                        comparison_failed |= not matches
                        real_worst = max([real_worst]+diffs)
                        comparison = dict(cluster=name, twist=list(t), Sz=dsz, K=K, dim=dim,
                                          comparison='real_vs_complex', vectors=[rr['vectors'], rc['vectors']],
                                          vector_bytes=[rr['vector_bytes'], rc['vector_bytes']], real=rr, complex=rc,
                                          relative_differences=diffs, passed=matches)
                        for result in (rr, rc):
                            result.pop('A', None); result.pop('B', None)
                        print(json.dumps(comparison), flush=True); report.append(comparison)
                e_gpu, K_min, vectors, vector_bytes = min(mins)
                e_ref = scipy_reference(tt, nup)[0]
                worst = max(worst, abs(e_gpu-e_ref))
                row = dict(cluster=name, twist=list(t), Sz=dsz, g=tt.g, K_min=K_min, E_lean2=e_gpu, E_scipy=float(e_ref),
                           diff=e_gpu-float(e_ref), vectors=vectors, vector_bytes=vector_bytes)
                print(json.dumps(row), flush=True); report.append(row)
    gworst = 0.0
    for name in [c for c in a.gpu_ref.split(',') if c]:
        for t in ((0, 0), (1, 0), (0, 1), (1, 1)):
            tt = TwistTorus(name, t)
            for dsz in (0, 1):
                nup = tt.N//2+dsz
                for K in range(tt.g):
                    eng = TwistEngine(tt, nup, K)
                    r = eng.lowest(nev=1, tol=1e-13)
                    d1 = eng.dim; del eng; free_gpu()
                    ref = edc_gpu.GPUKEngine(tt.model, nup, tt.group, tt.chars(K))
                    e2 = ref.ground_energy(tol=1e-13)[0] if ref.dim else None
                    d2 = ref.dim; del ref; free_gpu()
                    if isinstance(e2, list):
                        e2 = e2[0]
                    diff = (r['energies'][0]-e2) if (r['energies'] and e2 is not None) else None
                    if diff is not None:
                        gworst = max(gworst, abs(diff))
                    row = dict(cluster=name, twist=list(t), Sz=dsz, K=K, dim_lean2=d1, dim_full=d2,
                               E_lean2=r['energies'][0] if r['energies'] else None, E_full=e2, diff=diff,
                               vectors=r['vectors'], vector_bytes=r['vector_bytes'])
                    print(json.dumps(row), flush=True); report.append(row)
    summary = dict(max_abs_vs_scipy=worst, max_abs_vs_GPUKEngine=gworst,
                   max_scaled_difference_real_vs_complex=real_worst, real_vs_complex_failed=comparison_failed)
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(dict(rows=report, summary=summary), fh, indent=1)
    if worst > 1e-8 or gworst > 1e-8 or comparison_failed:
        print('CHECK FAILED', flush=True)
        sys.exit(3)
    print('CHECK PASSED', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('info'); p.add_argument('--clusters', default='12,18b,24,30,36d'); p.set_defaults(f=cmd_info)
    p = sub.add_parser('run'); p.add_argument('--cluster', required=True); p.add_argument('--twist', default='0,1')
    p.add_argument('--sz', default='0,1'); p.add_argument('--K', default='all'); p.add_argument('--nev', type=int, default=2)
    p.add_argument('--real', choices=('auto', 'on', 'off'), default='auto')
    p.add_argument('--residual', type=int, choices=(0, 1), default=0)
    p.add_argument('--out', default=None); p.set_defaults(f=cmd_run)
    p = sub.add_parser('check'); p.add_argument('--clusters', default='12,18b,24'); p.add_argument('--gpu-ref', default='18b,24,30')
    p.add_argument('--out', default=None); p.set_defaults(f=cmd_check)
    p = sub.add_parser('uinfo'); p.add_argument('--clusters', default='12,18b,24,30,36d'); p.set_defaults(f=cmd_uinfo)
    p = sub.add_parser('urun'); p.add_argument('--cluster', required=True); p.add_argument('--theta', required=True)
    p.add_argument('--sz', default='0,1'); p.add_argument('--k', default='all'); p.add_argument('--nev', type=int, default=2)
    p.add_argument('--out', default=None); p.set_defaults(f=cmd_urun)
    p = sub.add_parser('ucheck'); p.add_argument('--clusters', default='12,18b,24,30'); p.add_argument('--scipy', default='12,18b,24')
    p.add_argument('--seam', default=None); p.add_argument('--out', default=None); p.set_defaults(f=cmd_ucheck)
    a = ap.parse_args(); a.f(a)
