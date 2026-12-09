#!/usr/bin/env python3
"""Correlation of local Boolean parity motifs with the sign of an exact state of the kagome torus (NQS request E7).
The definition was sealed before any data in AI-assisted-discovery/NQS/results/2026-12-09_e7-36d-parity-spectrum/README.md
(sha256 17033947d5d79bbe9b175d6902aea7f449abe0951ee432e0bd755dac5eb04884); this module implements it.

State: edc.ed.amplitude.SectorState (one block, real characters), sigma_i = +1 for up, chi_M = prod_{i in M} sigma_i,
    c_M = sum_sigma |psi|^2 sgn psi chi_M = sum_sigma |psi| psi chi_M,     m_M = sum_sigma psi^2 chi_M,
over all N/2-up configurations.  Translations t of the torus: psi(T_t sigma) = lambda_t psi(sigma), (T_t sigma)_{t(i)} =
sigma_i, lambda_t = +-1 the characters of the block on its translations (checked: c_{t(M)} = lambda_t c_M).
Local candidates: subsets S of the star (edc.ed.star order, code with star site 0 as the high bit) of degree 3..12, one
per class of translations among star subsets (smallest code kept).  Feature F_S = sum_t lambda_t chi_{t(S)}:
    E[sgn F_S] = 12 c_S,  E[F_S] = m_S sum_t lambda_t,  E[F_S F_S'] = 12 sum_u lambda_u m_{S xor u(S')}.
Fit: the top 16 by |c_S| (equal within 1e-10 relative: smaller code first), least squares of sgn psi on a constant and
the 16 features in the |psi|^2 measure; R^2 = b^T C^+ b / (1 - c_empty^2), C, b centered.  Random pools: the degree
histogram of the local candidates, subsets of all sites inside no star, one member per translation class (the drawn
mask is kept; classes are keyed by their smallest image), 200 pools from a fixed seed; the same selection and fit.  Gate per block: R^2_local / median R^2_random > 5.

The sums over the full space: one sweep generates the configurations star code x environment in the engine's labels
(as SectorState.star_rdm) and their amplitudes; chi_M(sigma) = (-1)^|M| (-1)^popc(sigma & M).  Default (method=wht): the
partial Walsh-Hadamard transform of Sweeper (star = 12 sites, environment = the rest; per environment configuration
the 12-bit WHT, then the environment parities; tiles of TE environment configurations, compensated sums between tiles,
no atomics, the same order on CPU and GPU).  method=brute: every (mask, configuration) pair (GPU kernel mask_sums, or C),
the reference.  The star marginals sum_env |psi| psi and sum_env psi^2 per star code come from the same sweep; their
12-bit Walsh-Hadamard transforms give c_S and m_S of every star subset.  Only identical masks are merged: no symmetry
of the state is used to reduce the sums, so the checks of README section 6 stay independent.

    python -m edc.ed.parity run A1x,A1y,A2x,A2y SECTOR OUT_DIR [part=0/1] [pools=200] [seed=20261209] [state=DIR]
                                [device=gpu|cpu] [method=wht|brute]
    python -m edc.ed.parity combine OUT_FILE PART.json [PART.json ...]
run: part 0 also does the local fit and the checks; each part does pools i*P/n .. (i+1)*P/n - 1.  state=DIR: the state
exported by edc.ed.amplitude export (no Lanczos).  combine: host only.  Run from the repository root with
PYTHONPATH=src:. ; on a compute node."""
import json
import math
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

TOP, POOLS, SEED, TIE_REL = 16, 200, 20261209, 1e-10
MPT, THREADS, TILE = 16, 256, 1024
STALL = 1000                 # random_pools: batches without a new class before it gives up
TE = 2048                    # environment tile of the partial WHT: fixes the order of every sum (same on CPU and GPU)
KERNEL = r"""
#define MPT %d
#define TILE %d
extern "C" __global__ void mask_sums(const unsigned int* __restrict__ clo, const unsigned int* __restrict__ chi,
    const double* __restrict__ w, long long n, const unsigned int* __restrict__ mlo, const unsigned int* __restrict__ mhi,
    int nm, double* __restrict__ out) {
  __shared__ unsigned int sl[TILE]; __shared__ unsigned int sh[TILE]; __shared__ double sw[TILE];
  const int m0 = (blockIdx.x * blockDim.x + threadIdx.x) * MPT;
  unsigned int ml[MPT], mh[MPT]; double acc[MPT];
#pragma unroll
  for (int q = 0; q < MPT; q++) { int m = m0 + q; bool ok = m < nm; ml[q] = ok ? mlo[m] : 0u; mh[q] = ok ? mhi[m] : 0u; acc[q] = 0.0; }
  long long per = (n + gridDim.y - 1) / gridDim.y; long long a = (long long)blockIdx.y * per; long long b = a + per < n ? a + per : n;
  for (long long t0 = a; t0 < b; t0 += TILE) {
    int cnt = (int)(b - t0 < TILE ? b - t0 : TILE);
    __syncthreads();
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) { sl[j] = clo[t0 + j]; sh[j] = chi[t0 + j]; sw[j] = w[t0 + j]; }
    __syncthreads();
    for (int j = 0; j < cnt; j++) {
      unsigned int cl = sl[j], ch = sh[j]; double wj = sw[j];
#pragma unroll
      for (int q = 0; q < MPT; q++) acc[q] += (__popc((cl & ml[q]) ^ (ch & mh[q])) & 1) ? -wj : wj;
    }
  }
#pragma unroll
  for (int q = 0; q < MPT; q++) { int m = m0 + q; if (m < nm) atomicAdd(out + m, acc[q]); }
}
""" % (MPT, TILE)
# Partial WHT.  wht_cols: column j of a tile of W (rows = star codes `codes`, row-major, leading dimension ld): the 12-bit
# Walsh-Hadamard transform sum_a (-1)^popc(a & A) W(a, j) in shared memory, written for the active A (out[k TE + j]).
# env_sums: for every output q, sum over the ncol columns of row row[q] of X of (-1)^popc(env_j & B_q) X(row, j), in 32-column
# groups (two levels), then added to (sum, comp) with Neumaier compensation.  One thread per output, fixed order, no atomics.
PWHT_BODY = r"""
#define TE @TE@
#define WHT_COL(S, J) \
  for (int h = 1; h < 4096; h <<= 1) { FOR_T(t, 2048) { int lo = (t / h) * 2 * h + (t % h); double u = S[lo], v = S[lo + h]; S[lo] = u + v; S[lo + h] = u - v; } SYNC }
#define ENV_SUM(Q, EV) { \
  const double* x = X + (long long)row[Q] * ld + col0; unsigned int b = B[Q]; double tot = 0.0; \
  for (int j0 = 0; j0 < ncol; j0 += 32) { int j1 = j0 + 32 < ncol ? j0 + 32 : ncol; double part = 0.0; \
    for (int j = j0; j < j1; j++) { double v = x[j]; part += (POPC32(EV(j) & b) & 1) ? -v : v; } tot += part; } \
  double s0 = sum[Q], c0 = comp[Q], t1 = s0 + tot; \
  if (fabs(s0) >= fabs(tot)) c0 += (s0 - t1) + tot; else c0 += (tot - t1) + s0; \
  sum[Q] = t1; comp[Q] = c0; }
"""
PWHT_CUDA = r"""
#define POPC32(x) __popc(x)
#define FOR_T(t, n) for (int t = threadIdx.x; t < (n); t += blockDim.x)
#define SYNC __syncthreads();
""" + PWHT_BODY + r"""
extern "C" __global__ void wht_cols(const double* __restrict__ W, long long ld, long long col0, int ncol,
    const unsigned short* __restrict__ codes, int ns, const unsigned short* __restrict__ act, int na, double* __restrict__ out) {
  __shared__ double s[4096]; const int j = blockIdx.x; if (j >= ncol) return;
  FOR_T(a, 4096) s[a] = 0.0; SYNC
  FOR_T(i, ns) s[codes[i]] = W[(long long)i * ld + col0 + j]; SYNC
  WHT_COL(s, j)
  FOR_T(k, na) out[(long long)k * TE + j] = s[act[k]];
}
extern "C" __global__ void env_sums(const double* __restrict__ X, long long ld, long long col0, int ncol,
    const unsigned int* __restrict__ env, const int* __restrict__ row, const unsigned int* __restrict__ B, int nq,
    double* __restrict__ sum, double* __restrict__ comp) {
  __shared__ unsigned int se[TE];
  FOR_T(j, ncol) se[j] = env[j]; SYNC
  const int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= nq) return;
#define EVS(j) se[j]
  ENV_SUM(q, EVS)
}
"""
PWHT_C = r"""
#include <math.h>
#include <string.h>
#include <stdint.h>
#define POPC32(x) __builtin_popcount(x)
#define FOR_T(t, n) for (int t = 0; t < (n); t++)
#define SYNC
""" + PWHT_BODY + r"""
void wht_cols(const double* W, long long ld, long long col0, int ncol, const unsigned short* codes, int ns,
              const unsigned short* act, int na, double* out) {
#pragma omp parallel
 { double s[4096];
#pragma omp for schedule(static)
  for (int j = 0; j < ncol; j++) {
   memset(s, 0, sizeof s);
   FOR_T(i, ns) s[codes[i]] = W[(long long)i * ld + col0 + j];
   WHT_COL(s, j)
   FOR_T(k, na) out[(long long)k * TE + j] = s[act[k]];
  } }
}
void env_sums(const double* X, long long ld, long long col0, int ncol, const unsigned int* env, const int* row,
              const unsigned int* B, int nq, double* sum, double* comp) {
#define EVG(j) env[j]
#pragma omp parallel for schedule(static)
 for (int q = 0; q < nq; q++) ENV_SUM(q, EVG)
}
void mask_sums(const uint64_t* cfg, const double* w, long long n, const uint64_t* masks, int nm, double* out) {
#pragma omp parallel for schedule(dynamic, 4)
 for (int q = 0; q < nm; q++) { uint64_t m = masks[q]; double acc = 0.0;
  for (long long i = 0; i < n; i++) acc += (__builtin_popcountll(cfg[i] & m) & 1) ? -w[i] : w[i];
  out[q] += acc; }
}
"""


def wht_parity(f, k=12):
    """{S: sum_a f(a) chi_S(a)} for all star codes S, sigma = +1 for a set bit: (-1)^|S| times the Walsh-Hadamard transform."""
    h = np.array(f, dtype=np.float64).copy()
    for b in range(k):
        h = h.reshape(-1, 2, 1 << b); h = np.stack([h[:, 0] + h[:, 1], h[:, 0] - h[:, 1]], axis=1).reshape(-1)
    pc = np.array([bin(s).count('1') for s in range(1 << k)])
    return np.where(pc % 2, -h, h)


class Sweeper:
    """The full S_z = 0 space of a SectorState in chunks, the star marginals, and parity sums of mask lists.
    chi_M(sigma) = (-1)^|M| (-1)^popc(sigma & M) (sigma_i = +1 for up).  method 'wht' (default): partial Walsh-Hadamard
    transform, U = the star (12 sites), V = the environment: per environment configuration beta the 12-bit WHT
    W~(A, beta) of w(., beta), then S(A, B) = sum_beta (-1)^popc(beta & B) W~(A, beta) and the sum over M = (A, B) is
    (-1)^(|A| + |B|) S(A, B); environment tiles of TE columns, Neumaier between tiles, the same order on CPU and GPU
    (bit-identical for the same state).  method 'brute': every (mask, configuration) pair (GPU kernel mask_sums, or C on the
    CPU), the reference."""

    def __init__(self, S, chunk_bytes=6 << 30, te=TE):
        from edc.ed.star import _rank
        self.S, self.xp, self.gpu = S, S.xp, S.device == 'gpu'
        self.star = S.star; self.k = len(self.star); self.env = [t for t in range(S.N) if t not in set(self.star)]
        assert self.k == 12 and len(self.env) <= 32, 'star of 12 sites, environment of at most 32'
        self.codes, _ = _rank(self.k); self.chunk_bytes = chunk_bytes; self.te = te = int(te)
        assert 32 <= te <= 4096 and te % 32 == 0
        if self.gpu:
            import cupy as cp
            mod = cp.RawModule(code=KERNEL); self.kern = mod.get_function('mask_sums')
            mod = cp.RawModule(code=PWHT_CUDA.replace('@TE@', str(te))); self._wht, self._env = mod.get_function('wht_cols'), mod.get_function('env_sums')
        else:
            import ctypes
            import edc
            lib, _, _ = edc.compile_source(PWHT_C.replace('@TE@', str(te)), 'parity'); V, I = ctypes.c_void_p, ctypes.c_int
            lib.wht_cols.argtypes = [V, ctypes.c_longlong, ctypes.c_longlong, I, V, I, V, I, V]
            lib.env_sums.argtypes = [V, ctypes.c_longlong, ctypes.c_longlong, I, V, V, V, I, V, V]
            lib.mask_sums.argtypes = [V, V, ctypes.c_longlong, V, I, V]
            self.lib = lib

    def mask_engine(self, masks):
        """Site masks (LatticeCluster labels, python ints) -> (low, high) words in the engine's labels."""
        new = self.S.new; M = np.array(masks, dtype=np.uint64); out = np.zeros_like(M)
        for t in range(self.S.N):
            out |= ((M >> np.uint64(t)) & np.uint64(1)) << np.uint64(int(new[t]))
        return (out & np.uint64(0xffffffff)).astype(np.uint32), (out >> np.uint64(32)).astype(np.uint32)

    def mask_split(self, masks):
        """Site masks -> (A, B): A the star code of M & star (star site i = bit 11 - i), B the environment code (bit u =
        environment site u)."""
        M = np.array(masks, dtype=np.uint64); A = np.zeros(len(M), dtype=np.int64); B = np.zeros(len(M), dtype=np.int64)
        for i, t in enumerate(self.star):
            A |= ((M >> np.uint64(t)) & np.uint64(1)).astype(np.int64) << (self.k - 1 - i)
        for u, t in enumerate(self.env):
            B |= ((M >> np.uint64(t)) & np.uint64(1)).astype(np.int64) << u
        return A, B

    # -------------------------------------------------------------- device calls
    def _wht_cols(self, W, ld, col0, ncol, codes, act, out):
        if self.gpu:
            self._wht((ncol,), (256,), (W, np.int64(ld), np.int64(col0), np.int32(ncol), codes, np.int32(len(codes)), act, np.int32(len(act)), out))
        else:
            self.lib.wht_cols(W.ctypes.data, ld, col0, ncol, codes.ctypes.data, len(codes), act.ctypes.data, len(act), out.ctypes.data)

    def _env_sums(self, X, ld, col0, ncol, env, row, B, acc):
        nq = len(row)
        if nq == 0:
            return
        if self.gpu:
            self._env(((nq + 255)//256,), (256,), (X, np.int64(ld), np.int64(col0), np.int32(ncol), env, row, B, np.int32(nq), acc[0], acc[1]))
        else:
            self.lib.env_sums(X.ctypes.data, ld, col0, ncol, env.ctypes.data, row.ctypes.data, B.ctypes.data, nq, acc[0].ctypes.data, acc[1].ctypes.data)

    def _brute(self, cfg, w, mset):
        """Unsigned parity sums sum w (-1)^popc(cfg & M) added to mset's output (the reference path)."""
        xp = self.xp; n = len(cfg)
        if mset['n'] == 0 or n == 0:
            return 0
        if self.gpu:
            clo = (cfg & xp.uint64(0xffffffff)).astype(xp.uint32); chi = (cfg >> xp.uint64(32)).astype(xp.uint32)
            nm = mset['n']; bx = (nm + THREADS*MPT - 1)//(THREADS*MPT); by = max(1, min(4096, (2*132*4)//bx + 1))
            self.kern((bx, by), (THREADS,), (clo, chi, w, np.int64(n), mset['lo'], mset['hi'], np.int32(nm), mset['out']))
        else:
            self.lib.mask_sums(cfg.ctypes.data, w.ctypes.data, n, mset['eng'].ctypes.data, mset['n'], mset['out'].ctypes.data)
        return n*mset['n']

    def _mask_set(self, masks, method):
        xp = self.xp; masks = list(masks); n = len(masks); sign = 1.0 - 2.0*(popcount64(np.array(masks, dtype=np.uint64)) % 2) if n else np.zeros(0)
        out = dict(n=n, sign=sign)
        if method == 'brute':
            lo, hi = self.mask_engine(masks); eng = (hi.astype(np.uint64) << np.uint64(32)) | lo.astype(np.uint64)
            out.update(lo=xp.asarray(lo), hi=xp.asarray(hi), eng=np.ascontiguousarray(eng), out=xp.zeros(n))
            return out
        A, B = self.mask_split(masks); order = np.lexsort((B, A))           # outputs grouped by A: shared rows of W~
        act, arow = np.unique(A, return_inverse=True)
        assert np.array_equal(popcount64(A.astype(np.uint64)) + popcount64(B.astype(np.uint64)), popcount64(np.array(masks, dtype=np.uint64)))
        out.update(sign=sign, order=order, act=xp.asarray(act.astype(np.uint16)), row=xp.asarray(arow[order].astype(np.int32)),
                   B=xp.asarray(B[order].astype(np.uint32)), acc=(xp.zeros(n), xp.zeros(n)))
        return out

    def _result(self, mset, method):
        host = lambda a: a.get() if hasattr(a, 'get') else np.asarray(a)
        if mset['n'] == 0:
            return np.zeros(0)
        if method == 'brute':
            return host(mset['out'])*mset['sign']
        r = np.empty(mset['n']); r[mset['order']] = host(mset['acc'][0]) + host(mset['acc'][1])
        return r*mset['sign']

    def sweep(self, signed_masks=(), unsigned_masks=(), marginals=False, method='wht'):
        """One pass: sum_sigma |psi| psi chi_M (signed) and psi^2 chi_M (unsigned) for the mask lists, and the star
        marginals g = sum_env |psi| psi, h = sum_env psi^2 per star code (same tiles and compensation as 'wht').
        Returns (signed sums, unsigned sums, g, h, statistics)."""
        assert method in ('wht', 'brute')
        xp = self.xp; S = self.S; k = self.k; ne = len(self.env); t0 = time.time()
        sets = [self._mask_set(signed_masks, method), self._mask_set(unsigned_masks, method)]
        g = np.zeros(1 << k); h = np.zeros(1 << k); n_cfg = 0; pairs = 0
        star_eng = S.new[self.star]; env_eng = S.new[self.env]
        e_all = xp.arange(1 << ne, dtype=xp.uint64); e_pc = _popcount(e_all, xp)
        te = self.te; Wt = xp.empty(te*(1 << k)) if method == 'wht' else None
        for p in range(k + 1):
            m = S.nup - p
            if not 0 <= m <= ne:
                continue
            a = xp.asarray(self.codes[p].astype(np.uint64)); SP = xp.zeros_like(a); ns = len(SP)
            codes16 = xp.asarray(self.codes[p].astype(np.uint16))
            for i in range(k):
                SP |= ((a >> xp.uint64(k - 1 - i)) & xp.uint64(1)) << xp.uint64(int(star_eng[i]))
            ec = e_all[e_pc == m]; EP = xp.zeros_like(ec)
            for u in range(ne):
                EP |= ((ec >> xp.uint64(u)) & xp.uint64(1)) << xp.uint64(int(env_eng[u]))
            ec32 = ec.astype(xp.uint32); del ec
            step = max(te, int(self.chunk_bytes//(40*ns))//te*te)          # cfg, psi and two weights per entry; whole tiles
            marg = [(xp.zeros(ns), xp.zeros(ns)), (xp.zeros(ns), xp.zeros(ns))]
            rows = xp.arange(ns, dtype=xp.int32); zeros = xp.zeros(ns, dtype=xp.uint32)
            for c0 in range(0, len(EP), step):
                cfg = (SP[:, None] | EP[None, c0:c0 + step]).ravel(); psi = S.amplitudes_engine(cfg)
                n = len(cfg); n_cfg += n; nc = n//ns
                ws = xp.abs(psi)*psi; wu = psi*psi                          # products stored: no contraction into the sums
                if method == 'brute':
                    pairs += self._brute(cfg, ws, sets[0]) + self._brute(cfg, wu, sets[1])
                del cfg, psi
                for t in range(0, nc, te):
                    tn = min(te, nc - t); env = ec32[c0 + t:c0 + t + tn]
                    if marginals:
                        self._env_sums(ws, nc, t, tn, env, rows, zeros, marg[0]); self._env_sums(wu, nc, t, tn, env, rows, zeros, marg[1])
                    if method != 'wht':
                        continue
                    for w, ms in ((ws, sets[0]), (wu, sets[1])):
                        if ms['n'] == 0:
                            continue
                        self._wht_cols(w, nc, t, tn, codes16, ms['act'], Wt)
                        self._env_sums(Wt, te, 0, tn, env, ms['row'], ms['B'], ms['acc']); pairs += tn*ms['n']
                del ws, wu
            host = lambda v: v.get() if hasattr(v, 'get') else v
            g[self.codes[p]] = host(marg[0][0]) + host(marg[0][1]); h[self.codes[p]] = host(marg[1][0]) + host(marg[1][1])
            del SP, EP, ec32
        if self.gpu:
            xp.cuda.Stream.null.synchronize()
        sec = time.time() - t0
        return (self._result(sets[0], method), self._result(sets[1], method), g, h,
                dict(method=method, configurations=int(n_cfg), mask_configuration_pairs=int(pairs), seconds=round(sec, 1),
                     pairs_per_second=pairs/max(sec, 1e-9)))


def _popcount(c, xp):
    from edc.ed.amplitude import _popcount as pc
    return pc(c, xp)


# ----------------------------------------------------------------------------------- subsets, translations, the fit
class Images:
    """Site masks (numpy uint64, LatticeCluster labels) under the translations: tables over 12-bit pieces of the mask."""

    def __init__(self, perms, N):
        self.T, self.N = len(perms), N; self.pieces = (N + 11)//12; v = np.arange(1 << 12, dtype=np.uint64)
        self.tab = np.zeros((self.T, self.pieces, 1 << 12), dtype=np.uint64)
        for t, p in enumerate(perms):
            for c in range(self.pieces):
                for b in range(12):
                    site = 12*c + b
                    if site < N:
                        self.tab[t, c] |= ((v >> np.uint64(b)) & np.uint64(1)) << np.uint64(int(p[site]))

    def apply(self, t, M):
        M = np.asarray(M, dtype=np.uint64); out = np.zeros_like(M)
        for c in range(self.pieces):
            out |= self.tab[t, c][((M >> np.uint64(12*c)) & np.uint64(0xfff)).astype(np.int64)]
        return out

    def all(self, M):
        """(T, len(M)) images."""
        return np.stack([self.apply(t, M) for t in range(self.T)])


def translations(S):
    """Site permutations of the translations of the torus and their characters lambda_t (real)."""
    perms, chars, ops = S.cl.group(S.k, S.irrep); nt = S.cl.n1*S.cl.m
    assert ops[0] == 'E'
    lam = np.array(chars[:nt]); assert np.abs(lam.imag).max() < 1e-12 and np.allclose(np.abs(lam.real), 1)
    return np.array(perms[:nt]), lam.real


def star_code_masks(star, codes):
    """Site masks (uint64) of star codes (star site i = bit len(star)-1-i of the code)."""
    codes = np.asarray(codes, dtype=np.uint64); out = np.zeros_like(codes); k = len(star)
    for i, t in enumerate(star):
        out |= ((codes >> np.uint64(k - 1 - i)) & np.uint64(1)) << np.uint64(int(t))
    return out


def popcount64(x):
    x = np.asarray(x, dtype=np.uint64); n = np.zeros(x.shape, dtype=np.int64)
    for b in range(64):
        n += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return n


def local_candidates(star, img):
    """Star codes of degree 3..12, one per translation class among star subsets (smallest code)."""
    codes = np.arange(1, 1 << len(star), dtype=np.uint64); codes = codes[popcount64(codes) >= 3]
    masks = star_code_masks(star, codes); code_of = dict(zip(masks.tolist(), codes.tolist()))
    imgs = img.all(masks)                                                  # (T, n)
    key = np.array([min(code_of.get(int(x), 1 << 62) for x in imgs[:, j]) for j in range(len(masks))])
    keep = key == codes.astype(np.int64)
    return codes[keep].astype(np.int64).tolist()


def random_pools(N, stars, img, hist, pools, seed):
    """pools x random site masks inside no star, degree histogram hist, one member per translation class: the drawn mask
    is kept; classes are keyed by their smallest image.  Drawn in batches from one generator (deterministic for a given
    seed).  Raises when STALL consecutive batches add no new class (the histogram cannot be filled on this torus: on 18
    sites fewer degree-3 classes lie outside the stars than the local candidates have); a histogram that
    can be filled draws exactly as before."""
    rng = np.random.default_rng(seed); stars = np.array(stars, dtype=np.uint64); out = []
    for _ in range(pools):
        pool, seen = [], set()
        for d in sorted(hist):
            got = 0; idle = 0
            while got < hist[d]:
                idle += 1
                if idle > STALL:
                    raise RuntimeError(f'random pools: degree {d}, {got} of {hist[d]} translation classes outside the stars; '
                                       f'none new in {STALL} batches')
                B = 4*(hist[d] - got) + 64
                idx = np.argsort(rng.random((B, N)), axis=1)[:, :d].astype(np.uint64)
                M = np.bitwise_or.reduce(np.uint64(1) << idx, axis=1)
                inside = ((M[:, None] & stars[None, :]) == M[:, None]).any(axis=1)
                key = img.all(M).min(axis=0)
                for m_, k_, bad in zip(M.tolist(), key.tolist(), inside.tolist()):
                    if bad or k_ in seen:
                        continue
                    seen.add(k_); pool.append(m_); got += 1; idle = 0
                    if got == hist[d]:
                        break
        out.append(pool)
    return out


def select(cands, c, key):
    """The top TOP of cands by |c| (equal within TIE_REL relative: smaller key first), the members of the tie group at
    the cut, and every candidate down to the cut."""
    mx = max(abs(c[x]) for x in cands) or 1.0; q = {x: round(abs(c[x])/(TIE_REL*mx)) for x in cands}
    order = sorted(cands, key=lambda x: (-q[x], key(x))); cut = q[order[TOP - 1]]
    return order[:TOP], [x for x in order if q[x] == cut], [x for x in order if q[x] >= cut]


def gram_masks(sel, img):
    """Masks S_a xor u(S_b), a <= b, every translation u; and the masks S_a."""
    s = np.array(sel, dtype=np.uint64); U = img.all(s); out = set(sel)
    for a in range(len(sel)):
        out.update((s[a] ^ U[:, a:]).ravel().tolist())
    return sorted(out)


def fit(sel, c, m, c_empty, img, lam):
    """R^2 of sgn psi on a constant and the features of sel (site masks; c, m dicts over masks)."""
    n = len(sel); T = img.T; y = np.array([T*c[s] for s in sel]); EF = np.array([m[s]*lam.sum() for s in sel])
    s = np.array(sel, dtype=np.uint64); U = img.all(s); G = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            G[a, b] = G[b, a] = T*sum(lam[u]*m[int(s[a] ^ U[u, b])] for u in range(T))
    C = G - np.outer(EF, EF); bvec = y - c_empty*EF; var = 1 - c_empty**2
    r2 = float(bvec @ np.linalg.pinv(C, rcond=1e-12) @ bvec/var)
    rk = lambda A: int(np.linalg.matrix_rank(A, tol=1e-10*max(np.abs(A).max(), 1e-300)))
    return dict(R2=r2, rank_gram=rk(G), rank_centered=rk(C), size=n)


# ----------------------------------------------------------------------------------- driver
def run(A1, A2, sector, out, part=(0, 1), pools=POOLS, seed=SEED, device='gpu', state=None, method='wht', pool_hist=None):
    """pool_hist (tests on small tori only): degree histogram of the random pools instead of that of the local candidates,
    which a small test torus (18 sites) cannot fill; recorded in the output.  Not part of the sealed definition."""
    from edc.ed.amplitude import SectorState
    t0 = time.time()
    S = SectorState(A1, A2, sector, device, state=state) if state else SectorState(A1, A2, sector, device)
    rec = S.record(); W = Sweeper(S)
    trans, lam = translations(S); img = Images(trans, S.N); star = S.star; i, n = part
    reps = local_candidates(star, img); rmask = star_code_masks(star, reps).tolist(); codeof = dict(zip(rmask, reps))
    hist = {}
    for x in reps:
        d = bin(x).count('1'); hist[d] = hist.get(d, 0) + 1
    stars = img.all(np.array([star_code_masks(star, [(1 << 12) - 1])[0]], dtype=np.uint64))[:, 0].tolist()
    if pool_hist is not None:
        rec['pool_degree_histogram_override'] = {str(d): v for d, v in sorted(pool_hist.items())}
    allpools = random_pools(S.N, stars, img, hist if pool_hist is None else pool_hist, pools, seed); mine = list(range(i*pools//n, (i + 1)*pools//n))
    signed = sorted({M for j in mine for M in allpools[j]}); extra = []
    if i == 0:
        probe = rmask[:: max(1, len(rmask)//8)][:8]
        extra = sorted(set(img.all(np.array(probe, dtype=np.uint64)).ravel().tolist()) | set(rmask[:TOP]))
    s1, _, g, hm, st1 = W.sweep(signed + extra, marginals=True, method=method); csig = dict(zip(signed + extra, s1))
    cS = wht_parity(g); mS = wht_parity(hm); c_empty = float(g.sum())
    rec.update(part=[i, n], pools=pools, seed=seed, method=method, state=str(state) if state else None, local_candidates=len(reps), degree_histogram={str(d): v for d, v in sorted(hist.items())},
               norm=float(hm.sum()), c_empty=c_empty, sweep_signed=st1)
    loc_c = {M: float(cS[codeof[M]]) for M in rmask}; masks_loc = []
    if i == 0:
        par = 0 if S.flip == 1 else 1                                    # flip parity: singlet only even, triplet only odd degrees
        deg = popcount64(np.arange(1 << 12))
        rec['checks'] = dict(parity_forbidden_max_abs_c=float(np.abs(cS[1:][deg[1:] % 2 != par]).max()),
                             allowed_max_abs_c=float(np.abs(cS[1:][deg[1:] % 2 == par]).max()),
                             kernel_vs_wht_max_abs=float(max(abs(csig[M] - loc_c[M]) for M in rmask[:TOP])),
                             translation_covariance_max_abs=float(max(abs(csig[int(img.apply(t, [M])[0])] - lam[t]*csig[M]) for M in probe for t in range(img.T))),
                             plain_sum_over_translates_max_abs=float(max(abs(sum(csig[int(x)] for x in img.all([M])[:, 0])) for M in probe)) if S.flip == -1 else None,
                             degree_1_2_c={str(x): float(cS[x]) for x in range(1, 1 << 12) if deg[x] <= 2})
        top, tie, down = select(rmask, loc_c, lambda M: codeof[M])
        masks_loc = sorted(set(gram_masks(top, img)) | set(gram_masks(down, img)))
    sel = {j: select(allpools[j], csig, lambda M: M)[0] for j in mine}
    masks_rnd = sorted({x for j in mine for x in gram_masks(sel[j], img)})
    um = sorted(set(masks_loc) | set(masks_rnd) | {0})
    _, s2, _, _, st2 = W.sweep(unsigned_masks=um, method=method); m = dict(zip(um, s2)); rec['sweep_unsigned'] = st2
    rec['m_empty'] = float(m[0])
    rec['random'] = [dict(pool=j, **fit(sel[j], csig, m, c_empty, img, lam), selected=[hex(x) for x in sel[j]]) for j in mine]
    if i == 0:
        rec['local'] = dict(fit(top, loc_c, m, c_empty, img, lam), selected=[dict(code=codeof[M], degree=bin(codeof[M]).count('1'), c=loc_c[M]) for M in top],
                            tie_group_size=len(tie), R2_with_whole_tie_group=fit(down, loc_c, m, c_empty, img, lam)['R2'] if len(down) > TOP else None,
                            size_with_whole_tie_group=len(down))
        np.savez(Path(out)/'local_spectrum.npz', c=cS, m=mS, g=g, h=hm, candidates=np.array(reps))
    rec['seconds_total'] = round(time.time() - t0, 1)
    with open(Path(out)/f'part{i}of{n}.json', 'w') as f:
        json.dump(rec, f, indent=1)
    return rec


def combine(files):
    parts = [json.load(open(f)) for f in files]; loc = next(p for p in parts if 'local' in p)
    r2 = np.array([r['R2'] for p in parts for r in p['random']]); n = len(r2)
    out = dict(E=loc['E'], k=loc['k'], irrep=loc['irrep'], flip=loc['flip'], pools=n, R2_local=loc['local']['R2'],
               R2_random_median=float(np.median(r2)), R2_random_q95=float(np.quantile(r2, 0.95)),
               ratio=loc['local']['R2']/float(np.median(r2)) if np.median(r2) > 0 else None, checks=loc['checks'], local=loc['local'])
    out['gate_passed'] = bool(out['ratio'] is not None and out['ratio'] > 5); out['complete'] = n == loc['pools']
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'combine':
        res = combine(argv[2:]); json.dump(res, open(argv[1], 'w'), indent=1); print(json.dumps(res, indent=1)); return
    if len(argv) < 4 or argv[0] != 'run':
        raise SystemExit(__doc__)
    a = list(map(int, argv[1].split(','))); out = Path(argv[3]); out.mkdir(parents=True, exist_ok=True)
    opt = dict(x.split('=', 1) for x in argv[4:]); i, n = map(int, opt.get('part', '0/1').split('/'))
    rec = run(a[:2], a[2:], argv[2], out, (i, n), int(opt.get('pools', POOLS)), int(opt.get('seed', SEED)), opt.get('device', 'gpu'),
              opt.get('state'), opt.get('method', 'wht'))
    print(json.dumps({x: rec[x] for x in rec if x in ('E', 'checks', 'local', 'sweep_signed', 'sweep_unsigned', 'seconds_total')}, indent=1))


if __name__ == '__main__':
    main()
