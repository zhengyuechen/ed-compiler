#!/usr/bin/env python3
"""Version A of the code-specialisation experiment: the matrix-free product of
edc_sub.py (B, generated per lattice) as ONE lattice-independent C kernel that reads the lattice at run time.

Same algorithm, same tables (MINT, KARG, SPTR, SIDX, PTK, phases, Lin tables, BITS/RANK/ST, couplings CPL), same order
of every floating-point operation.  What B writes into its source and A reads from memory instead:
  * the sizes NS, W, SH, NR, LB, NH, NUPC, NB, LOWB, RESTM, FULL       (B: #define constants)
  * each coset representative c as a list of (shift d, mask m): c(s) = OR_d ((s & m_d) << d)
                                                                      (B: one expression per coset, constants inlined)
  * each bond family as a list of (shift d, mask m): u = OR_d ((s ^ (s >> d)) & m_d), the mask of all its first sites,
    and its flip masks FLIP[f][a]                                    (B: one expression per family, static arrays)
  * the number of cosets and of families as loop bounds              (B: unrolled)
  * the field loop                                                   (B: present only if the model has a field)
The byte tables PTK of the elements of K are run-time data in both.  A is compiled once (per real/complex and rank
width) for every lattice; B is generated and compiled per lattice and sector structure.
Usage: lib = build(real, rank64); bind(lib, eng) with a SubEngine eng (CPU, no stored connectivity); mv as in B."""
import ctypes, time
import numpy as np
import edc

SRC = r'''
#include <stdint.h>
#include <math.h>
#include <complex.h>
#include <omp.h>
#define DEV static inline
#define POPC64(x) __builtin_popcountll(x)
#define FFS64(x) __builtin_ffsll(x)
typedef uint64_t st_t; typedef int64_t i64; typedef uint64_t u64;
#ifdef REAL
typedef double vt;
#define ISONE(z) (fabs((z) - 1.0) > 1e-9)
DEV vt cplx(double r, double i) { return r; }
#else
typedef double _Complex vt;
#define ISONE(z) (fabs(creal(z) - 1.0) + fabs(cimag(z)) > 1e-9)
DEV vt cplx(double r, double i) { return r + i * I; }
#endif
#ifdef RANK64
typedef unsigned long long rank_t;
#else
typedef unsigned rank_t;
#endif
#ifndef FIXSIZE
static int NS, W, SH, NR, LB, NUPC, NB, NCOS, NF, HASH; static i64 NH; static u64 LOWB, RESTM, FULL;
#endif
static const unsigned* MINT; static const unsigned short* KARG; static const int* SPTR; static const unsigned short* SIDX;
static const unsigned long long* PTK; static const double *CKR, *CKI, *CCR, *CCI; static const long long* JAP; static const unsigned* JB;
static const unsigned long long* LOWS; static const long long* OFF; static const int* QIDX; static const unsigned* QMIN; static const long long* OFFQ;
static const unsigned long long* BITS; static const rank_t* RANK; static const unsigned long long* ST; static const double* CPL;
static long long NQ, NWD; static int STOREF;
static const int *CG_OFF, *CG_SH, *FG_OFF, *FG_SH; static const u64 *CG_MK, *FG_MK, *FMALL, *FLIP;
void bind(void** p, long long nq, long long nwd, int store) {
  MINT = p[0]; KARG = p[1]; SPTR = p[2]; SIDX = p[3]; PTK = p[4]; CKR = p[5]; CKI = p[6]; CCR = p[7]; CCI = p[8]; JAP = p[9]; JB = p[10];
  LOWS = p[11]; OFF = p[12]; QIDX = p[13]; QMIN = p[14]; OFFQ = p[15]; BITS = p[16]; RANK = p[17]; ST = p[18]; CPL = p[19];
  NQ = nq; NWD = nwd; STOREF = store; }
void bind_lattice(const long long* iv, const unsigned long long* uv, void** q) {
#ifndef FIXSIZE
  NS = (int)iv[0]; W = (int)iv[1]; SH = (int)iv[2]; NR = (int)iv[3]; LB = (int)iv[4]; NUPC = (int)iv[5]; NB = (int)iv[6];
  NCOS = (int)iv[7]; NF = (int)iv[8]; HASH = (int)iv[9]; NH = iv[10]; LOWB = uv[0]; RESTM = uv[1]; FULL = uv[2];
#endif
  CG_OFF = q[0]; CG_SH = q[1]; CG_MK = q[2]; FG_OFF = q[3]; FG_SH = q[4]; FG_MK = q[5]; FMALL = q[6]; FLIP = q[7]; }
DEV st_t appk(int k, st_t s) { const unsigned long long* t = PTK + (i64)(k >> 1) * NB * 256; st_t r = 0;
  for (int c = 0; c < NB; c++) r |= t[c * 256 + ((s >> (8 * c)) & 255)]; return (k & 1) ? (r ^ FULL) : r; }
DEV vt chik(int k) { return cplx(CKR[k], CKI[k]); }
DEV vt chic(int c) { return cplx(CCR[c], CCI[c]); }
DEV st_t capply(int ci, st_t s) { st_t r = 0;
  for (int g = CG_OFF[ci]; g < CG_OFF[ci + 1]; g++) { int d = CG_SH[g]; st_t v = s & CG_MK[g]; r |= d >= 0 ? (v << d) : (v >> (-d)); } return r; }
DEV st_t rep_of(st_t t, int* stab, vt* ph) { st_t best = ~(st_t)0; int cnt = 0; vt p = 1.0;
  for (int ci = 0; ci < NCOS; ci++) { st_t u = capply(ci, t); unsigned x = (unsigned)(u >> SH); unsigned mt = MINT[x];
    if ((st_t)mt <= (best >> SH)) { int k0 = KARG[x]; st_t v0 = appk(k0, u);
      for (int q = SPTR[mt]; q < SPTR[mt + 1]; q++) { int h = SIDX[q]; st_t v = h ? appk(h, v0) : v0;
        if (v < best) { best = v; cnt = 1; p = chik(h) * chik(k0) * chic(ci); } else if (v == best) cnt++; } } }
  *stab = cnt; *ph = p; return best; }
DEV int stab_if_rep(st_t s) { int cnt = 0; unsigned st = (unsigned)(s >> SH);
  for (int ci = 0; ci < NCOS; ci++) { st_t u = capply(ci, s); unsigned x = (unsigned)(u >> SH); unsigned mt = MINT[x]; if (mt < st) return 0;
    if (mt == st) { int k0 = KARG[x]; st_t v0 = appk(k0, u);
      for (int q = SPTR[mt]; q < SPTR[mt + 1]; q++) { int h = SIDX[q]; st_t v = h ? appk(h, v0) : v0;
        if (v < s) return 0; if (v == s) { cnt++; vt z = chik(h) * chik(k0) * chic(ci); if (ISONE(z)) return 0; } } } }
  return cnt; }
DEV long long index_of(st_t r) { unsigned mt = (unsigned)(r >> SH); st_t rho = r & RESTM; int p = NUPC - POPC64((u64)mt);
  return OFFQ[QIDX[mt]] + JAP[(i64)p * NH + (i64)(rho >> LB)] + JB[rho & LOWB]; }
DEV st_t state_at(i64 f) { int lo = 0, hi = (int)NQ - 1;
  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (OFFQ[mid] <= f) lo = mid; else hi = mid - 1; }
  i64 rr = f - OFFQ[lo]; unsigned mt = QMIN[lo]; int p = NUPC - POPC64((u64)mt); const long long* ja = JAP + (i64)p * NH;
  int a = 0, b = (int)NH - 1; while (a < b) { int mid = (a + b + 1) >> 1; if (ja[mid] <= rr) a = mid; else b = mid - 1; }
  int pl = p - POPC64((u64)a); st_t rho = ((st_t)a << LB) | LOWS[OFF[pl] + (rr - ja[a])];
  return ((st_t)mt << SH) | rho; }
DEV st_t state_of_row(i64 i) { i64 lo = 0, hi = NWD - 1;
  while (lo < hi) { i64 mid = (lo + hi + 1) >> 1; if ((i64)RANK[mid] <= i) lo = mid; else hi = mid - 1; }
  u64 word = BITS[lo]; int k = (int)(i - (i64)RANK[lo]); for (int t = 0; t < k; t++) word &= word - 1;
  return state_at(lo * 64 + (FFS64(word) - 1)); }
DEV vt row(i64 i, const vt* x) { st_t s = STOREF ? ST[i] : state_of_row(i); double d = CPL[2 * NF * NS]; vt acc = 0.0;
  for (int fi = 0; fi < NF; fi++) {
    st_t u = 0; for (int g = FG_OFF[fi]; g < FG_OFF[fi + 1]; g++) { int dd = FG_SH[g]; st_t sh = dd > 0 ? (s >> dd) : (s << (-dd)); u |= (s ^ sh) & FG_MK[g]; }
    u64 mall = FMALL[fi]; const u64* flip = FLIP + (i64)fi * NS; const double* cxy = CPL + (i64)fi * NS; const double* wz = CPL + (i64)(NF + fi) * NS;
    { st_t z = u & mall; while (z) { int a = FFS64(z) - 1; z &= z - 1; d -= 2.0 * wz[a]; } }
    { st_t fl = u & mall; while (fl) { int a = FFS64(fl) - 1; fl &= fl - 1; int sj; vt ph; st_t r = rep_of(s ^ flip[a], &sj, &ph);
        u64 f = (u64)index_of(r); u64 wd = BITS[f >> 6]; if (!((wd >> (f & 63)) & 1ull)) continue;
        i64 j = (i64)RANK[f >> 6] + POPC64(wd & ((1ull << (f & 63)) - 1)); acc += (cxy[a] * sqrt((double)sj)) * ph * x[j]; } } }
  if (HASH) for (int k = 0; k < NS; k++) d += CPL[2 * NF * NS + 1 + k] * (double)((s >> k) & 1);
  int st; vt ph; rep_of(s, &st, &ph); return d * x[i] + acc / sqrt((double)st); }
DEV u64 bits_word(i64 w, i64 n) { u64 word = 0; for (int b = 0; b < 64 && w * 64 + b < n; b++) if (stab_if_rep(state_at(w * 64 + b))) word |= 1ull << b; return word; }
void mv(const vt* x, vt* y, i64 n, int accumulate) {
#pragma omp parallel for schedule(dynamic, 1024)
  for (i64 i = 0; i < n; i++) { vt r = row(i, x); y[i] = accumulate ? y[i] + r : r; } }
void rep_bits(u64* out, i64 nw, i64 n) {
#pragma omp parallel for schedule(dynamic, 256)
  for (i64 w = 0; w < nw; w++) out[w] = bits_word(w, n); }
void make_reps(st_t* st, i64 nw) {
#pragma omp parallel for schedule(dynamic, 256)
  for (i64 w = 0; w < nw; w++) { u64 word = BITS[w]; i64 k = (i64)RANK[w];
    while (word) { int b = __builtin_ctzll(word); word &= word - 1; st[k++] = state_at(w * 64 + b); } } }
'''


def build(real, rank64=False, fixed=None):
    """Compile A (once per real/complex and rank width).  Returns (library, seconds; 0-ish when cached).
    fixed (ablation): the description of describe(); its sizes and loop bounds (NS ... FULL, numbers of cosets and
    families, field flag) become compile-time constants, the shift groups, masks and flip masks stay run-time data."""
    head = ('#define REAL\n' if real else '') + ('#define RANK64\n' if rank64 else '')
    if fixed is not None:
        iv, uv = fixed['iv'], fixed['uv']
        names = ('NS', 'W', 'SH', 'NR', 'LB', 'NUPC', 'NB', 'NCOS', 'NF', 'HASH', 'NH')
        head += '#define FIXSIZE\n' + ''.join(f'#define {n} {int(v)}\n' for n, v in zip(names, iv))
        head += ''.join(f'#define {n} {int(v)}ull\n' for n, v in zip(('LOWB', 'RESTM', 'FULL'), uv))
    lib, sec, _ = edc.compile_source(head + SRC, 'gsub')
    V = ctypes.c_void_p
    for name, args in (('bind', [V, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]), ('bind_lattice', [V, V, V]),
                       ('mv', [V, V, ctypes.c_int64, ctypes.c_int]), ('rep_bits', [V, ctypes.c_int64, ctypes.c_int64]),
                       ('make_reps', [V, ctypes.c_int64])):
        getattr(lib, name).argtypes = args; getattr(lib, name).restype = None
    return lib, sec


def describe(eng):
    """The lattice and sector structure of a SubEngine as run-time arrays (what B writes into its source)."""
    t0 = time.perf_counter()
    L, w, nup, cosets, nK, nbytes, real, flip, target, rank64 = eng._src_args
    m2 = eng._m2; g = edc.Gen(m2, nup, None, 1, 'static'); fams = g.fams
    NR = L - w; LB = NR // 2
    cg_off, cg_sh, cg_mk = [0], [], []
    for c in cosets:
        for d, m in sorted(edc.shift_groups([(i, c[i]) for i in range(L)]).items()):
            cg_sh.append(d); cg_mk.append(m)
        cg_off.append(len(cg_sh))
    fg_off, fg_sh, fg_mk, fmall, flipm = [0], [], [], [], []
    for f in fams:
        ff = {a: v for a, v in f.items() if a != '_meta'}
        for d, m in sorted(edc.shift_groups([(a, b) for a, (b, _, _) in ff.items()]).items()):
            fg_sh.append(d); fg_mk.append(m)
        fg_off.append(len(fg_sh)); fmall.append(sum(1 << a for a in ff))
        fl = [0]*L
        for a, (b, _, _) in ff.items():
            fl[a] = (1 << a) | (1 << b)
        flipm += fl
    d = dict(iv=np.array([L, w, L - w, NR, LB, nup, nbytes, len(cosets), len(fams), int(np.any(m2.h != 0)), 1 << (NR - LB)], np.int64),
             uv=np.array([(1 << LB) - 1, (1 << NR) - 1, (1 << L) - 1], np.uint64),
             q=[np.array(cg_off, np.int32), np.array(cg_sh, np.int32), np.array(cg_mk, np.uint64), np.array(fg_off, np.int32),
                np.array(fg_sh, np.int32), np.array(fg_mk, np.uint64), np.array(fmall, np.uint64), np.array(flipm, np.uint64)],
             groups_per_coset=np.diff(cg_off).tolist(), groups_per_family=np.diff(fg_off).tolist(), families=len(fams), cosets=len(cosets))
    d['seconds'] = time.perf_counter() - t0
    return d


def bind(lib, eng, desc):
    P = lambda a: ctypes.c_void_p(a.ctypes.data)
    desc['_q'] = (ctypes.c_void_p*8)(*[a.ctypes.data for a in desc['q']])
    lib.bind_lattice(P(desc['iv']), P(desc['uv']), desc['_q'])
    ptrs = (ctypes.c_void_p*len(eng.ORDER))(*[eng.arrs[k].ctypes.data for k in eng.ORDER])
    lib.bind(ptrs, ctypes.c_longlong(eng.nq), ctypes.c_longlong(eng.nwd), ctypes.c_int(int(eng.store)))
    desc['_ptrs'] = ptrs
