#!/usr/bin/env python3
"""Three-layout product with the layout conversions computed inside the kernels (no index table per vector entry).

Compact basis, column by column of layout C (spectator word of sublattice C = an orbit representative c): if c has a
trivial stabiliser every word of the other two sublattices is a basis state, addressed by its rank; otherwise the
canonical words (smallest rank in their orbit under the stabiliser of c) are marked in a bitmap with rank counters,
and listed once for the way back. pack: every layout entry finds its compact row by table look-ups in tables of
2^Nc entries (representative of the spectator word, action of one group element on a sublattice word, ranks) and one
load from the vector. unpack: every compact row finds its entry in the layout the same way.

Usage: layout3_fly.py A1x,A1y,A2x,A2y [check] [baseline]
"""
import sys, os, time, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layout3_proto as lp

KERNELS = r'''
struct Tab { const int* GT; const int* REP; const int* GIF; const int* COL; const int* OFFT; const int* IDX; };

extern "C" __global__ void pack(const double* x, double* X, const unsigned int* W, const int* COLS,
        const int* GT, const int* REP, const int* GIF, const int* COL, const int* OFFT, const int* IDX,
        const int* STN, const int* STOFF, const int* STLIST, const long long* CB, const long long* BOFF, const int* TRIV,
        const unsigned long long* BITS, const long long* RANKC,
        int S, int M, long long n, int Nc, int nG, int half, int maxM) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    const int NW = 1 << Nc; const unsigned int full = NW - 1;
    unsigned int w = W[r], a[3]; int S1 = (S + 1) % 3, S2 = (S + 2) % 3;
    a[S] = (unsigned int)COLS[col]; a[S1] = w & full; a[S2] = w >> Nc;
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
    X[i] = x[j] * sqrt((double)ssz);
}

extern "C" __global__ void unpack(const double* Y, double* y, const unsigned int* WCAT, const long long* WOFF,
        const int* GT, const int* REP, const int* GIF, const int* COL, const int* OFFT, const int* IDX,
        const long long* CSTART, const int* BP, const int* BREP, const int* BTRIV, const long long* BSEL,
        const int* SEL, const unsigned char* SELSZ, const long long* BASE, const int* MS,
        int S, long long n, int nblocks, int Nc, int nG, int half) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    int lo = 0, hi = nblocks - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (CSTART[mid] <= r) lo = mid; else hi = mid - 1; }
    long long loc = r - CSTART[lo]; int p0 = BP[lo]; long long rank; double sc = 1.0;
    if (BTRIV[lo]) rank = loc; else { rank = SEL[BSEL[lo] + loc]; sc = rsqrt((double)SELSZ[BSEL[lo] + loc]); }
    const int NW = 1 << Nc; const unsigned int full = NW - 1;
    unsigned int w = WCAT[WOFF[p0] + rank], a[3]; a[0] = w & full; a[1] = w >> Nc; a[2] = (unsigned int)BREP[lo];
    int S1 = (S + 1) % 3, S2 = (S + 2) % 3;
    unsigned int c = a[S]; int rep = REP[S * NW + c], gf = GIF[S * NW + c], g = gf & 255; unsigned int f = (gf >> 8) ? full : 0u;
    unsigned int v1 = (unsigned int)GT[(S1 * nG + g) * NW + a[S1]] ^ f, v2 = (unsigned int)GT[(S2 * nG + g) * NW + a[S2]] ^ f;
    int q = half - __popc((unsigned int)rep);
    long long e = BASE[q] + ((long long)OFFT[(long long)q * NW + v2] + IDX[v1]) * MS[q] + COL[S * NW + rep];
    y[r] += Y[e] * sc;
}
'''

class Layout3Fly(lp.Layout3):
    def __init__(self, A1, A2, J=1.0, log=lambda *a: None):
        super().__init__(A1, A2, J, log, tables=False)
        t0 = time.perf_counter(); Nc, full, P2 = self.Nc, self.full, self.P2; S = 2
        maxM = int(max(int(m.max()) for m in self.M)); self.maxM = maxM
        CB = np.zeros(P2*maxM, np.int64); BOFF = np.zeros(P2*maxM, np.int64); TRIV = np.ones(P2*maxM, np.int32)
        blocks, SEL, SELSZ, BITS, RANKC = [], [], [], [], []; start = nsel = nwords = 0
        for p in range(P2):
            nrow, M = int(self.NROW[p]), int(self.M[S][p])
            if not nrow or not M: continue
            w = self.W[p]; w1, w2 = w & full, w >> Nc; rank = np.arange(nrow, dtype=np.int64)
            for col, c in enumerate(self.cols[S][p]):
                st = self.stab[S][int(c)]; cc = p*maxM+col; CB[cc] = start
                if len(st) == 1:
                    blocks.append((start, p, int(c), 1, 0)); start += nrow; continue
                rmin = rank.copy(); cnt = np.zeros(nrow, np.int64)
                for g, f in st:
                    rh = self.OFFT[p][self.GT[1, g][w2] ^ (full*f)] + self.IDX[self.GT[0, g][w1] ^ (full*f)]
                    rmin = np.minimum(rmin, rh); cnt += rh == rank
                canon = rmin == rank; sel = np.flatnonzero(canon)
                nw = (nrow+63)//64; pad = np.zeros(nw*64, bool); pad[:nrow] = canon
                BITS.append(np.packbits(pad, bitorder='little').view('<u8')); cs = np.cumsum(pad, dtype=np.int64)
                RANKC.append(np.concatenate([[0], cs[63::64]])[:nw]); TRIV[cc] = 0; BOFF[cc] = nwords; nwords += nw
                SEL.append(sel.astype(np.int32)); SELSZ.append(cnt[sel].astype(np.uint8))
                blocks.append((start, p, int(c), 0, nsel)); start += len(sel); nsel += len(sel)
        self.dim = start; self.blocks = blocks
        cat = lambda L_, dt: np.concatenate(L_).astype(dt) if L_ else np.zeros(1, dt)
        self.t = dict(CB=CB, BOFF=BOFF, TRIV=TRIV, BITS=cat(BITS, np.uint64), RANKC=cat(RANKC, np.int64), SEL=cat(SEL, np.int32), SELSZ=cat(SELSZ, np.uint8),
                      CSTART=np.array([b[0] for b in blocks]+[start], np.int64), BP=np.array([b[1] for b in blocks], np.int32),
                      BREP=np.array([b[2] for b in blocks], np.int32), BTRIV=np.array([b[3] for b in blocks], np.int32),
                      BSEL=np.array([b[4] for b in blocks], np.int64))
        NW = 1 << Nc
        STN = np.zeros(NW, np.int32); STOFF = np.zeros(NW, np.int32); STL = []
        for r, st in self.stab[S].items():
            STN[r] = len(st); STOFF[r] = len(STL); STL += [g | (f << 8) for g, f in st]
        self.t.update(STN=STN, STOFF=STOFF, STLIST=np.array(STL, np.int32), GT=self.GT.astype(np.int32).ravel(),
                      REP=np.concatenate(self.REP).astype(np.int32), GIF=np.concatenate([g | (f << 8) for g, f in zip(self.GI, self.GF)]).astype(np.int32),
                      COL=np.concatenate(self.COL).astype(np.int32), OFFT=self.OFFT.astype(np.int32).ravel(), IDX=self.IDX.astype(np.int32),
                      WCAT=np.concatenate(self.W).astype(np.uint32), WOFF=np.concatenate([[0], np.cumsum([len(w) for w in self.W])]).astype(np.int64))
        self.nsel = nsel; self.setup_seconds += time.perf_counter()-t0
        log(f'compact basis by columns {time.perf_counter()-t0:.1f} s; dimension {self.dim}; rows in columns with a stabiliser {nsel}')

    def rep_states(self):
        """Sublattice words (A, B, C) of all compact rows, in the order of this class (numpy; for checks)."""
        out = [np.zeros(self.dim, np.int64) for _ in range(3)]; t = self.t
        for b, (start, p, c, triv, so) in enumerate(self.blocks):
            n = int(t['CSTART'][b+1]-start); rank = np.arange(n) if triv else t['SEL'][so:so+n]
            w = self.W[p][rank]; out[0][start:start+n] = w & self.full; out[1][start:start+n] = w >> self.Nc; out[2][start:start+n] = c
        return out

    def to_gpu(self):
        import cupy as cp
        self.cp = cp; mod = cp.RawModule(code=lp.KERNEL + KERNELS, options=('--std=c++11',))
        self.kern, self.kpack, self.kunpack = mod.get_function('pair'), mod.get_function('pack'), mod.get_function('unpack')
        self.g = {k: cp.asarray(v) for k, v in self.t.items()}
        self.table_bytes = int(sum(v.nbytes for v in self.t.values()))
        self.gW = [cp.asarray(w.astype(np.uint32)) for w in self.W]; self.gOFF = [cp.asarray(o.astype(np.int32)) for o in self.OFFT]
        self.gIDX = self.g['IDX']; self.gMASK = [cp.asarray(m.astype(np.uint32)) for m in self.MASK]
        self.gCOLS = [[cp.asarray(c.astype(np.int32)) if len(c) else None for c in cs] for cs in self.cols]
        self.gBASE = [cp.asarray(b.astype(np.int64)) for b in self.BASE]; self.gM = [cp.asarray(m.astype(np.int32)) for m in self.M]
        n = max(self.nexp); self.gX = cp.empty(n, cp.float64); self.gY = cp.empty(n, cp.float64)
        self.times = dict(pack=0.0, pair=0.0, unpack=0.0, scale=0.0)

    def matvec_gpu(self, x, y, timed=False):
        cp = self.cp; sync = cp.cuda.Stream.null.synchronize; T = self.times; g = self.g; Nc = np.int32(self.Nc); nG = np.int32(self.nG); half = np.int32(self.half)
        def tick(key, t):
            if timed: sync(); T[key] += time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); y.fill(0.0); t = tick('scale', t)
        for S in range(3):
            n = self.nexp[S]; X, Y = self.gX[:n], self.gY[:n]
            for p in range(self.P2):
                nrow, M = int(self.NROW[p]), int(self.M[S][p])
                if not nrow or not M: continue
                b0 = int(self.BASE[S][p]); cnt = nrow*M
                self.kpack(((cnt+255)//256,), (256,), (x, X[b0:b0+cnt], self.gW[p], self.gCOLS[S][p], g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'], g['IDX'],
                           g['STN'], g['STOFF'], g['STLIST'], g['CB'], g['BOFF'], g['TRIV'], g['BITS'], g['RANKC'],
                           np.int32(S), np.int32(M), np.int64(cnt), Nc, nG, half, np.int32(self.maxM)))
            t = tick('pack', t)
            for p in range(self.P2):
                nrow, M = int(self.NROW[p]), int(self.M[S][p])
                if not nrow or not M: continue
                b0 = int(self.BASE[S][p]); cnt = nrow*M
                self.kern(((cnt+255)//256,), (256,), (X[b0:b0+cnt], Y[b0:b0+cnt], self.gW[p], self.gOFF[p], self.gIDX, self.gMASK[S],
                          np.int32(len(self.MASK[S])), np.int32(M), np.int64(cnt), Nc, np.float64(self.J)))
            t = tick('pair', t)
            self.kunpack(((self.dim+255)//256,), (256,), (Y, y, g['WCAT'], g['WOFF'], g['GT'], g['REP'], g['GIF'], g['COL'], g['OFFT'], g['IDX'],
                         g['CSTART'], g['BP'], g['BREP'], g['BTRIV'], g['BSEL'], g['SEL'], g['SELSZ'], self.gBASE[S], self.gM[S],
                         np.int32(S), np.int64(self.dim), np.int32(len(self.blocks)), Nc, nG, half))
            t = tick('unpack', t)

if __name__ == '__main__':
    import cupy as cp
    a = [int(v) for v in sys.argv[1].split(',')]; A1, A2 = (a[0], a[1]), (a[2], a[3]); opts = sys.argv[2:]
    say = lambda *s: print(*s, flush=True); sync = cp.cuda.Stream.null.synchronize
    lay = Layout3Fly(A1, A2, log=say); lay.to_gpu()
    info = dict(version='conversions on the fly', cluster=a, N=lay.N, dim=lay.dim, expanded=lay.nexp, rows_in_stabiliser_columns=lay.nsel,
                setup_seconds=lay.setup_seconds, table_bytes=lay.table_bytes, table_bytes_per_row=lay.table_bytes/lay.dim)
    if 'check' in opts:                                    # against the table version, through the map between the two orderings
        ref = lp.Layout3(A1, A2); perm = ref.cidx_entry[ref._entry(2, *lay.rep_states())]
        assert ref.dim == lay.dim and len(np.unique(perm)) == lay.dim
        xt = np.random.default_rng(5).standard_normal(ref.dim); yt = ref.matvec_np(xt)
        x = cp.asarray(xt[perm]); y = cp.empty_like(x); lay.matvec_gpu(x, y)
        info['rel_diff_vs_table_version'] = float(np.linalg.norm(cp.asnumpy(y)-yt[perm])/np.linalg.norm(yt))
    x = cp.asarray(np.random.default_rng(1).standard_normal(lay.dim)); y = cp.empty_like(x)
    lay.matvec_gpu(x, y); sync(); best = 1e9
    for _ in range(4):
        sync(); t = time.perf_counter(); lay.matvec_gpu(x, y); sync(); best = min(best, time.perf_counter()-t)
    for k in lay.times: lay.times[k] = 0.0
    for _ in range(3): lay.matvec_gpu(x, y, timed=True)
    info.update(matvec_seconds=best, phases_seconds={k: v/3 for k, v in lay.times.items()}, device_gib=cp.get_default_memory_pool().total_bytes()/2**30)
    t = time.perf_counter(); E, it = lp.lanczos_gpu(lay.matvec_gpu, lay.dim, cp); info.update(E=E, iterations=it, lanczos_seconds=time.perf_counter()-t)
    say(json.dumps(info))
    if 'baseline' in opts:
        del lay, x, y; cp.get_default_memory_pool().free_all_blocks()
        import edc_sub, edc_lattices as L
        cl = L.LatticeCluster('kagome', A1, A2)
        for name, stored in (('on_the_fly', False), ('stored', True)):
            t = time.perf_counter(); e = edc_sub.SubEngine(cl.heisenberg(1.0), cl.N//2, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored=stored)
            setup = time.perf_counter()-t; mv = e.time_matvec(); E, it, tl = e.ground_energy(tol=1e-11)
            say(json.dumps(dict(baseline=name, dim=e.dim, setup_seconds=setup, matvec_seconds=mv, E=E, iterations=it, lanczos_seconds=tl,
                                pool_gib=cp.get_default_memory_pool().total_bytes()/2**30)))
            del e; cp.get_default_memory_pool().free_all_blocks()
