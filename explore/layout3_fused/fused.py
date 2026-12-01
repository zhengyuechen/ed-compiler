#!/usr/bin/env python3
"""Layout3Fly with the pair operator folded straight into the compact vector (prototype).

Layout3Fly computes, for each spectator sublattice S, Y = H_pair X on every expanded entry and then gathers back one entry
per compact row (unpack).  In a column whose spectator word has a stabiliser several entries belong to the same compact
row; only one of them is read.  Here:
  pairfold   one thread per expanded entry; an entry that is not the canonical one of its stabiliser orbit (smallest rank
             under the stabiliser of the spectator word) returns at once; the canonical one computes its pair value, its
             compact index j and stabiliser size ssz (as pack does) and adds Y / sqrt(ssz) to y[j].  Each compact row has
             exactly one canonical entry per layout, so the writes do not collide.  No Y vector, no unpack.
  panels     optional: the expanded input X of one block of popcount is packed a few columns at a time into a small buffer
             (target: it stays in L2), and pairfold runs on that panel; no full-length X either.
The normalisation is that of Layout3Fly: X(entry) = x[j] sqrt(ssz) is sqrt(2 nG) times the full-space amplitude, so
H_pair X / sqrt(ssz) at the canonical entry is the contribution of this layout to (H x)[j].
"""
import time, math
import numpy as np
import edc_layout3 as l3

PAIRFOLD = r'''
__device__ __forceinline__ long long compact_of(const unsigned int* a, const int* GT, const int* REP, const int* GIF, const int* COL,
        const int* OFFT, const int* IDX, const int* STN, const int* STOFF, const int* STLIST, const long long* CB, const long long* BOFF,
        const int* TRIV, const unsigned long long* BITS, const long long* RANKC, int Nc, int nG, int half, int maxM, int* sszo) {
    const int NW = 1 << Nc; const unsigned int full = NW - 1;
    unsigned int c = a[2]; int rep = REP[2 * NW + c], gf = GIF[2 * NW + c], g = gf & 255; unsigned int f = (gf >> 8) ? full : 0u;
    unsigned int v1 = (unsigned int)GT[(0 * nG + g) * NW + a[0]] ^ f, v2 = (unsigned int)GT[(1 * nG + g) * NW + a[1]] ^ f;
    int p = half - __popc((unsigned int)rep); const int* off = OFFT + (long long)p * NW;
    long long rank = (long long)off[v2] + IDX[v1], rmin = rank; int ns = STN[rep], ssz = 1;
    if (ns > 1) {
        ssz = 0; const int* sl = STLIST + STOFF[rep];
        for (int k = 0; k < ns; k++) {
            int h = sl[k] & 255; unsigned int hf = (sl[k] >> 8) ? full : 0u;
            unsigned int u1 = (unsigned int)GT[(0 * nG + h) * NW + v1] ^ hf, u2 = (unsigned int)GT[(1 * nG + h) * NW + v2] ^ hf;
            long long rh = (long long)off[u2] + IDX[u1];
            if (rh < rmin) rmin = rh;
            if (rh == rank) ssz++;
        }
    }
    int cc = p * maxM + COL[2 * NW + rep]; long long j;
    if (TRIV[cc]) j = CB[cc] + rmin;
    else { long long b = BOFF[cc] + (rmin >> 6); j = CB[cc] + RANKC[b] + __popcll(BITS[b] & ((1ull << (rmin & 63)) - 1ull)); }
    *sszo = ssz; return j;
}

// one block of popcount p of layout S, columns COLS[0..M) (a panel: a slice of the block's columns)
extern "C" __global__ void pairfold(const double* X, double* y, const unsigned int* W, const int* COLS, const int* OFFP,
        const int* IDX, const unsigned int* MASK, int nb, double J, int mode,
        const int* GT, const int* REP, const int* GIF, const int* COL, const int* OFFT,
        const int* STN, const int* STOFF, const int* STLIST, const long long* CB, const long long* BOFF, const int* TRIV,
        const unsigned long long* BITS, const long long* RANKC,
        const int* STN3, const int* STOFF3, const int* STL3,
        int S, int M, long long n, int Nc, int nG, int half, int maxM, unsigned long long* CNT) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    const int NW = 1 << Nc; const unsigned int full = NW - 1, lom = full;
    unsigned int w = W[r], s = (unsigned int)COLS[col];
    int S1 = (S + 1) % 3, S2 = (S + 2) % 3;
    unsigned int lo = w & full, hi = w >> Nc;
    // canonical entry of its stabiliser orbit in this layout?
    int ns = STN3[S * NW + s];
    if (ns > 1) {
        const int* sl = STL3 + STOFF3[S * NW + s];
        for (int k = 0; k < ns; k++) {
            int h = sl[k] & 255; unsigned int hf = (sl[k] >> 8) ? full : 0u;
            unsigned int u1 = (unsigned int)GT[(S1 * nG + h) * NW + lo] ^ hf, u2 = (unsigned int)GT[(S2 * nG + h) * NW + hi] ^ hf;
            if ((long long)OFFP[u2] + IDX[u1] < r) return;
        }
    }
    double acc = 0.0; int anti = 0;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = w & m;
        if (t && t != m) { anti++; unsigned int v = w ^ m; long long rr = (long long)OFFP[v >> Nc] + IDX[v & lom]; if (mode == 0) acc += X[rr * M + col]; }
    }
    if (mode == 1) { atomicAdd(CNT, 1ull); atomicAdd(CNT + 1, (unsigned long long)anti); return; }
    unsigned int a[3]; a[S] = s; a[S1] = lo; a[S2] = hi; int ssz;
    long long j = compact_of(a, GT, REP, GIF, COL, OFFT, IDX, STN, STOFF, STLIST, CB, BOFF, TRIV, BITS, RANKC, Nc, nG, half, maxM, &ssz);
    y[j] += (0.25 * J * (nb - 2 * anti) * X[i] + 0.5 * J * acc) * rsqrt((double)ssz);
}

__device__ __forceinline__ bool canon_s(unsigned int lo, unsigned int hi, long long r, unsigned int s, const int* GT, const int* OFFP,
        const int* IDX, const int* STN3, const int* STOFF3, const int* STL3, int S, int Nc, int nG) {
    const int NW = 1 << Nc; const unsigned int full = NW - 1; int S1 = (S + 1) % 3, S2 = (S + 2) % 3;
    int ns = STN3[S * NW + s]; if (ns <= 1) return true;
    const int* sl = STL3 + STOFF3[S * NW + s];
    for (int k = 0; k < ns; k++) {
        int h = sl[k] & 255; unsigned int hf = (sl[k] >> 8) ? full : 0u;
        unsigned int u1 = (unsigned int)GT[(S1 * nG + h) * NW + lo] ^ hf, u2 = (unsigned int)GT[(S2 * nG + h) * NW + hi] ^ hf;
        if ((long long)OFFP[u2] + IDX[u1] < r) return false;
    }
    return true;
}

__device__ __forceinline__ unsigned int code_of(int ssz, const int* DIV, int ndiv) {
    for (int k = 0; k < ndiv; k++) if (DIV[k] == ssz) return (unsigned int)k;
    return 15u;
}

// pack that also records, per entry, its compact index and stabiliser code if it is canonical in layout S (else ~0u)
extern "C" __global__ void pack2(const double* x, double* X, unsigned int* JC, const unsigned int* W, const int* COLS, const int* OFFP,
        const int* IDX, const int* GT, const int* REP, const int* GIF, const int* COL, const int* OFFT,
        const int* STN, const int* STOFF, const int* STLIST, const long long* CB, const long long* BOFF, const int* TRIV,
        const unsigned long long* BITS, const long long* RANKC, const int* STN3, const int* STOFF3, const int* STL3, const int* DIV, int ndiv,
        int S, int M, long long n, int Nc, int nG, int half, int maxM) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    const unsigned int full = (1u << Nc) - 1u; unsigned int w = W[r], s = (unsigned int)COLS[col], lo = w & full, hi = w >> Nc;
    unsigned int a[3]; a[S] = s; a[(S + 1) % 3] = lo; a[(S + 2) % 3] = hi; int ssz;
    long long j = compact_of(a, GT, REP, GIF, COL, OFFT, IDX, STN, STOFF, STLIST, CB, BOFF, TRIV, BITS, RANKC, Nc, nG, half, maxM, &ssz);
    X[i] = x[j] * sqrt((double)ssz);
    JC[i] = canon_s(lo, hi, r, s, GT, OFFP, IDX, STN3, STOFF3, STL3, S, Nc, nG) ? ((unsigned int)j | (code_of(ssz, DIV, ndiv) << 28)) : 0xFFFFFFFFu;
}

// pair value of the canonical entries, added to y at the recorded compact index
extern "C" __global__ void fold2(const double* X, double* y, const unsigned int* JC, const unsigned int* W, const int* OFFP, const int* IDX,
        const unsigned int* MASK, int nb, double J, int M, long long n, int Nc, const double* ISQ) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned int jc = JC[i]; if (jc == 0xFFFFFFFFu) return;
    long long r = i / M; int col = (int)(i - r * M); unsigned int w = W[r], lom = (1u << Nc) - 1u; double acc = 0.0; int anti = 0;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = w & m;
        if (t && t != m) { anti++; unsigned int v = w ^ m; acc += X[((long long)OFFP[v >> Nc] + IDX[v & lom]) * M + col]; }
    }
    double sc = ISQ[jc >> 28];
    y[jc & 0x0FFFFFFFu] += (0.25 * J * (nb - 2 * anti) * X[i] + 0.5 * J * acc) * sc;
}

// Layout3Fly's pair kernel restricted to the canonical entries of layout S (Y elsewhere left as it is: unpack never reads it)
extern "C" __global__ void pairc(const double* X, double* Y, const unsigned int* W, const int* COLS, const int* OFFP, const int* IDX,
        const unsigned int* MASK, int nb, double J, const int* GT, const int* STN3, const int* STOFF3, const int* STL3,
        int S, int M, long long n, int Nc, int nG) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M); unsigned int w = W[r], lom = (1u << Nc) - 1u;
    if (!canon_s(w & lom, w >> Nc, r, (unsigned int)COLS[col], GT, OFFP, IDX, STN3, STOFF3, STL3, S, Nc, nG)) return;
    double acc = 0.0; int anti = 0;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = w & m;
        if (t && t != m) { anti++; unsigned int v = w ^ m; acc += X[((long long)OFFP[v >> Nc] + IDX[v & lom]) * M + col]; }
    }
    Y[i] = 0.25 * J * (nb - 2 * anti) * X[i] + 0.5 * J * acc;
}

// every expanded entry of one block: number of entries and of off-diagonal contributions (no canonical test)
extern "C" __global__ void countall(const unsigned int* W, const unsigned int* MASK, int nb, int M, long long n, unsigned long long* CNT) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned int w = W[i / M]; int anti = 0;
    for (int b = 0; b < nb; b++) { unsigned int m = MASK[b], t = w & m; if (t && t != m) anti++; }
    atomicAdd(CNT, 1ull); atomicAdd(CNT + 1, (unsigned long long)anti);
}
'''


class Layout3Fused(l3.Layout3Fly):
    def to_gpu(self):
        super().to_gpu()
        cp = self.cp
        mod = cp.RawModule(code=PAIRFOLD, options=('--std=c++11',))
        self.kfold, self.kcount = mod.get_function('pairfold'), mod.get_function('countall')
        self.kpack2, self.kfold2, self.kpairc = mod.get_function('pack2'), mod.get_function('fold2'), mod.get_function('pairc')
        NW = 1 << self.Nc
        STN3 = np.zeros(3*NW, np.int32); STOFF3 = np.zeros(3*NW, np.int32); L_ = []
        for S in range(3):
            for r, st in self.stab[S].items():
                STN3[S*NW+r] = len(st); STOFF3[S*NW+r] = len(L_); L_ += [g | (f << 8) for g, f in st]
        self.g.update(STN3=cp.asarray(STN3), STOFF3=cp.asarray(STOFF3), STL3=cp.asarray(np.array(L_, np.int32)))
        self.cnt = cp.zeros(2, cp.uint64)
        # stabiliser sizes divide the group order (2 nG with the spin flip): a 4-bit code per entry, index < 2^28
        self.divs = [d for d in range(1, 2*self.nG+1) if (2*self.nG) % d == 0]; assert len(self.divs) <= 15
        isq = np.full(16, np.nan); isq[:len(self.divs)] = 1/np.sqrt(self.divs)
        self.gDIV = cp.asarray(np.array(self.divs, np.int32)); self.gISQ = cp.asarray(isq)

    def _pack(self, S, p, x, X, cols, M):
        g = self.g; cnt = int(self.NROW[p])*M
        self.kpack(((cnt+255)//256,), (256,), (x, X, self.gW[p], cols, g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'], g['IDX'],
                   g['STN'], g['STOFF'], g['STLIST'], g['CB'], g['BOFF'], g['TRIV'], g['BITS'], g['RANKC'],
                   np.int32(S), np.int32(M), np.int64(cnt), np.int32(self.Nc), np.int32(self.nG), np.int32(self.half), np.int32(self.maxM)))

    def _fold(self, S, p, X, y, cols, M, mode=0):
        g = self.g; cnt = int(self.NROW[p])*M
        self.kfold(((cnt+255)//256,), (256,), (X, y, self.gW[p], cols, self.gOFF[p], g['IDX'], self.gMASK[S], np.int32(len(self.MASK[S])),
                   np.float64(self.J), np.int32(mode), g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'],
                   g['STN'], g['STOFF'], g['STLIST'], g['CB'], g['BOFF'], g['TRIV'], g['BITS'], g['RANKC'],
                   g['STN3'], g['STOFF3'], g['STL3'], np.int32(S), np.int32(M), np.int64(cnt), np.int32(self.Nc), np.int32(self.nG),
                   np.int32(self.half), np.int32(self.maxM), self.cnt))

    def _blocks(self, S):
        for p in range(self.P2):
            nrow, M = int(self.NROW[p]), int(self.M[S][p])
            if nrow and M:
                yield p, nrow, M

    def matvec_fused(self, x, y, timed=False):
        """Full-length X per layout (as Layout3Fly), no Y: pack, then pairfold."""
        cp = self.cp; sync = cp.cuda.Stream.null.synchronize; T = self.times
        def tick(key, t):
            if timed: sync(); T[key] = T.get(key, 0.0) + time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); y.fill(0.0); t = tick('zero', t)
        for S in range(3):
            X = self.gX[:self.nexp[S]]
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); self._pack(S, p, x, X[b0:b0+nrow*M], self.gCOLS[S][p], M)
            t = tick('pack', t)
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); self._fold(S, p, X[b0:b0+nrow*M], y, self.gCOLS[S][p], M)
            t = tick('fold', t)

    def panel_plan(self, budget_entries):
        """Column panels per (layout, popcount): a panel holds at most budget_entries expanded entries (at least one column)."""
        self.panels = []; mx = 0
        for S in range(3):
            for p, nrow, M in self._blocks(S):
                pc = max(1, min(M, budget_entries//nrow)); c0 = 0
                while c0 < M:
                    c1 = min(M, c0+pc); self.panels.append((S, p, c0, c1)); mx = max(mx, nrow*(c1-c0)); c0 = c1
        self.panel_entries = mx
        self.gPanel = self.cp.empty(mx, self.cp.float64)
        return len(self.panels), mx

    def matvec_panel(self, x, y):
        """Panels: pack a few columns into a small buffer, pairfold them; no full-length X or Y."""
        y.fill(0.0); P = self.gPanel
        for S, p, c0, c1 in self.panels:
            cols = self.gCOLS[S][p][c0:c1]; M = c1-c0
            self._pack(S, p, x, P, cols, M); self._fold(S, p, P, y, cols, M)

    # ---------------------------------------------------------------- compact index recorded by pack (no recomputation)
    def _pack2(self, S, p, x, X, JC, cols, M):
        g = self.g; cnt = int(self.NROW[p])*M
        self.kpack2(((cnt+255)//256,), (256,), (x, X, JC, self.gW[p], cols, self.gOFF[p], g['IDX'], g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'],
                    g['STN'], g['STOFF'], g['STLIST'], g['CB'], g['BOFF'], g['TRIV'], g['BITS'], g['RANKC'], g['STN3'], g['STOFF3'], g['STL3'],
                    self.gDIV, np.int32(len(self.divs)), np.int32(S), np.int32(M), np.int64(cnt), np.int32(self.Nc), np.int32(self.nG), np.int32(self.half), np.int32(self.maxM)))

    def _fold2(self, S, p, X, y, JC, M):
        cnt = int(self.NROW[p])*M
        self.kfold2(((cnt+255)//256,), (256,), (X, y, JC, self.gW[p], self.gOFF[p], self.g['IDX'], self.gMASK[S], np.int32(len(self.MASK[S])),
                    np.float64(self.J), np.int32(M), np.int64(cnt), np.int32(self.Nc), self.gISQ))

    def matvec_fused2(self, x, y, timed=False):
        """Full-length X and a 4-byte index per entry; no Y, no unpack, no recomputation of the compact index."""
        assert self.dim < 1 << 28
        cp = self.cp; sync = cp.cuda.Stream.null.synchronize; T = self.times
        if not hasattr(self, 'gJC'):
            self.gJC = cp.empty(max(self.nexp), cp.uint32)
        def tick(key, t):
            if timed: sync(); T[key] = T.get(key, 0.0) + time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); y.fill(0.0); t = tick('zero', t)
        for S in range(3):
            X, JC = self.gX[:self.nexp[S]], self.gJC[:self.nexp[S]]
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); self._pack2(S, p, x, X[b0:b0+nrow*M], JC[b0:b0+nrow*M], self.gCOLS[S][p], M)
            t = tick('pack2', t)
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); self._fold2(S, p, X[b0:b0+nrow*M], y, JC[b0:b0+nrow*M], M)
            t = tick('fold2', t)

    def matvec_panel2(self, x, y):
        """Panels with the recorded index: pack2 a few columns into small buffers, fold2 them."""
        assert self.dim < 1 << 28
        if getattr(self, 'gPJC', None) is None or len(self.gPJC) < self.panel_entries:
            self.gPJC = self.cp.empty(self.panel_entries, self.cp.uint32)
        y.fill(0.0); P, JC = self.gPanel, self.gPJC
        for S, p, c0, c1 in self.panels:
            cols = self.gCOLS[S][p][c0:c1]; M = c1-c0
            self._pack2(S, p, x, P, JC, cols, M); self._fold2(S, p, P, y, JC, M)

    def matvec_flycanon(self, x, y, timed=False):
        """Layout3Fly with the pair operator on the canonical entries only (pack, pairc, unpack as before)."""
        cp = self.cp; sync = cp.cuda.Stream.null.synchronize; T = self.times; g = self.g
        def tick(key, t):
            if timed: sync(); T[key] = T.get(key, 0.0) + time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); y.fill(0.0); t = tick('zero', t)
        Nc, nG, half = np.int32(self.Nc), np.int32(self.nG), np.int32(self.half)
        for S in range(3):
            n = self.nexp[S]; X, Y = self.gX[:n], self.gY[:n]
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); self._pack(S, p, x, X[b0:b0+nrow*M], self.gCOLS[S][p], M)
            t = tick('pack', t)
            for p, nrow, M in self._blocks(S):
                b0 = int(self.BASE[S][p]); cnt = nrow*M
                self.kpairc(((cnt+255)//256,), (256,), (X[b0:b0+cnt], Y[b0:b0+cnt], self.gW[p], self.gCOLS[S][p], self.gOFF[p], g['IDX'],
                            self.gMASK[S], np.int32(len(self.MASK[S])), np.float64(self.J), g['GT'], g['STN3'], g['STOFF3'], g['STL3'],
                            np.int32(S), np.int32(M), np.int64(cnt), Nc, nG))
            t = tick('pairc', t)
            self.kunpack(((self.dim+255)//256,), (256,), (Y, y, g['WCAT'], g['WOFF'], g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'], g['IDX'],
                         g['CSTART'], g['BP'], g['BREP'], g['BTRIV'], g['BSEL'], g['SEL'], g['SELSZ'], self.gBASE[S], self.gM[S],
                         np.int32(S), np.int64(self.dim), np.int32(len(self.blocks)), Nc, nG, half))
            t = tick('unpack', t)

    def counts(self):
        """(entries, off-diagonal contributions) over all expanded entries and over the canonical ones only."""
        cp = self.cp; out = {}
        for name in ('all', 'canonical'):
            self.cnt.fill(0)
            for S in range(3):
                for p, nrow, M in self._blocks(S):
                    n = nrow*M
                    if name == 'all':
                        self.kcount(((n+255)//256,), (256,), (self.gW[p], self.gMASK[S], np.int32(len(self.MASK[S])), np.int32(M), np.int64(n), self.cnt))
                    else:
                        self._fold(S, p, self.gX, self.gX, self.gCOLS[S][p], M, mode=1)
            cp.cuda.Stream.null.synchronize(); c = self.cnt.get(); out[name] = (int(c[0]), int(c[1]))
        return out
