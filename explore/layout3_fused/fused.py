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
        NW = 1 << self.Nc
        STN3 = np.zeros(3*NW, np.int32); STOFF3 = np.zeros(3*NW, np.int32); L_ = []
        for S in range(3):
            for r, st in self.stab[S].items():
                STN3[S*NW+r] = len(st); STOFF3[S*NW+r] = len(L_); L_ += [g | (f << 8) for g, f in st]
        self.g.update(STN3=cp.asarray(STN3), STOFF3=cp.asarray(STOFF3), STL3=cp.asarray(np.array(L_, np.int32)))
        self.cnt = cp.zeros(2, cp.uint64)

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
