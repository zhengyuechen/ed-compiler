#!/usr/bin/env python3
"""Prototype: one H x on a kagome torus with three layouts of the state vector (2026-11-22).

H = H_AB + H_BC + H_CA (A, B, C: the three kagome sublattices; every nearest-neighbour bond joins two of them). While
H_AB acts, the word of the third sublattice is a spectator. For a group that maps every sublattice onto itself
(translations, inversion, global spin flip) the vector is repacked so that the spectator word is an orbit
representative and the other two words run over all configurations of the right magnetisation ("layout" of that
sublattice). In a layout the same 2*Nc-spin operator acts on every spectator column, with no symmetry search and with
neighbouring columns adjacent in memory. One product is, for each of the three layouts,
    pack (gather from the compact vector)  ->  pair operator  ->  unpack (gather back, accumulate).
Here the two gathers use stored index tables, which is the cheapest the conversion can be: the test asks whether the
scheme pays at all, before any work on computing those maps on the fly.

Sector: momentum zero, trivial irrep of the point operations that preserve the cluster, spin-flip even, S_z = 0.
Usage:
  layout3_proto.py check A1x,A1y,A2x,A2y              full-space check of the product (small clusters, numpy)
  layout3_proto.py gpu   A1x,A1y,A2x,A2y [baseline]   GPU timing, ground-state energy; with "baseline" the existing
                                                      SubEngine (on the fly and stored) is timed in the same job
"""
import sys, os, time, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import edc_lattices as L

KERNEL = r'''
extern "C" __global__ void pair(const double* X, double* Y, const unsigned int* W, const int* OFF, const int* IDX,
                                const unsigned int* MASK, int nb, int M, long long n, int Nc, double J) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int w = W[r], lom = (1u << Nc) - 1u; double acc = 0.0; int anti = 0;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = w & m;
        if (t && t != m) { anti++; unsigned int v = w ^ m; long long rr = (long long)OFF[v >> Nc] + IDX[v & lom]; acc += X[rr * M + col]; }
    }
    Y[i] = 0.25 * J * (nb - 2 * anti) * X[i] + 0.5 * J * acc;
}
'''

class Layout3:
    def __init__(self, A1, A2, J=1.0, log=lambda *a: None, tables=True):
        t0 = time.perf_counter()
        cl = L.LatticeCluster('kagome', A1, A2); self.cl, self.J = cl, J
        N, Nc = cl.N, cl.Nc; self.N, self.Nc = N, Nc; full = (1 << Nc) - 1; self.full = full; half = N//2
        perms, chars, ops = cl.group((0.0, 0.0), 'X0'); nG = len(perms); self.nG = nG
        sub = np.arange(N)//Nc
        assert all(sub[p[t]] == sub[t] for p in perms for t in range(N)), 'the group must map every sublattice onto itself'
        words = np.arange(1 << Nc, dtype=np.int64)
        GT = np.zeros((3, nG, 1 << Nc), np.int64)          # action of group element g on the word of sublattice S
        for S in range(3):
            for g, p in enumerate(perms):
                for c in range(Nc):
                    GT[S, g] |= ((words >> c) & 1) << (p[S*Nc+c]-S*Nc)
        pc = np.zeros(1 << Nc, np.int64)
        for c in range(Nc): pc += (words >> c) & 1
        IDX = np.zeros(1 << Nc, np.int64); LOWS = []
        for n in range(Nc+1):
            m = pc == n; IDX[m] = np.arange(m.sum()); LOWS.append(words[m])
        comb = np.array([math.comb(Nc, n) for n in range(Nc+1)], np.int64)
        P2 = 2*Nc+1
        OFFT = np.zeros((P2, 1 << Nc), np.int64); NROW = np.zeros(P2, np.int64); W = []
        for p in range(P2):
            nlo = p-pc; ok = (nlo >= 0) & (nlo <= Nc); c = np.where(ok, comb[np.clip(nlo, 0, Nc)], 0)
            OFFT[p] = np.concatenate([[0], np.cumsum(c)[:-1]]); NROW[p] = c.sum()
            W.append(np.concatenate([LOWS[p-pc[h]] | (h << Nc) for h in range(1 << Nc) if ok[h]]) if NROW[p] else np.zeros(0, np.int64))
        self.GT, self.pc, self.IDX, self.OFFT, self.NROW, self.W, self.P2, self.half = GT, pc, IDX, OFFT, NROW, W, P2, half
        # spectator words: representative, a group element that reaches it, columns, stabilisers
        self.REP, self.GI, self.GF, self.COL, self.M, self.BASE, self.cols, self.stab = [], [], [], [], [], [], [], []
        for S in range(3):
            best = np.full(1 << Nc, 1 << 40, np.int64); bg = np.zeros(1 << Nc, np.int64); bf = np.zeros(1 << Nc, np.int64)
            for g in range(nG):
                for f in (0, 1):
                    cand = GT[S, g] ^ (full*f); m = cand < best; best[m] = cand[m]; bg[m] = g; bf[m] = f
            reps = np.unique(best); COL = np.zeros(1 << Nc, np.int64); M = np.zeros(P2, np.int64); cols = []
            for p in range(P2):
                cp_ = reps[pc[reps] == half-p]; cols.append(cp_); M[p] = len(cp_); COL[cp_] = np.arange(len(cp_))
            self.REP.append(best); self.GI.append(bg); self.GF.append(bf); self.COL.append(COL); self.M.append(M); self.cols.append(cols)
            self.BASE.append(np.concatenate([[0], np.cumsum(NROW*M)]))
            self.stab.append({int(r): [(g, f) for g in range(nG) for f in (0, 1) if (int(GT[S, g, r]) ^ (full*f)) == int(r)] for r in reps})
        self.nexp = [int(b[-1]) for b in self.BASE]
        log(f'tables {time.perf_counter()-t0:.1f} s; expanded entries per layout {self.nexp}')
        self._masks()
        if not tables:
            self.setup_seconds = time.perf_counter()-t0; return
        # compact basis = canonical entries of layout C (spectator 2, active words A, B)
        S = 2; n = self.nexp[S]; canon = np.zeros(n, bool); ecan = np.zeros(n, np.int32); ssz = np.ones(n, np.uint8)
        for p in range(P2):
            nrow, M = int(NROW[p]), int(self.M[S][p])
            if not nrow or not M: continue
            base = int(self.BASE[S][p]); w = W[p]; w1, w2 = w & full, w >> Nc; rank = np.arange(nrow, dtype=np.int64)
            for col, c in enumerate(self.cols[S][p]):
                st = self.stab[S][int(c)]; rmin = rank; cnt = np.ones(nrow, np.int64)
                if len(st) > 1:
                    rmin = rank.copy(); cnt = np.zeros(nrow, np.int64)
                    for g, f in st:
                        rh = OFFT[p][GT[1, g][w2] ^ (full*f)] + IDX[GT[0, g][w1] ^ (full*f)]
                        rmin = np.minimum(rmin, rh); cnt += rh == rank
                sl = slice(base+col, base+nrow*M, M)
                canon[sl] = rmin == rank; ecan[sl] = base+rmin*M+col; ssz[sl] = cnt
        self.CE = np.flatnonzero(canon).astype(np.int32); self.dim = len(self.CE)
        cid = np.cumsum(canon, dtype=np.int64)-1; self.cidx_entry = cid[ecan].astype(np.int32); del cid, ecan, canon
        self.sqrtn = np.sqrt(2.0*nG/ssz[self.CE]); del ssz
        log(f'compact basis {time.perf_counter()-t0:.1f} s; dimension {self.dim}')
        # pack tables P[S] (layout entry -> compact index) and unpack tables U[S] (compact index -> layout entry)
        self.P, self.U = [None]*3, [None]*3
        self.P[2] = self.cidx_entry; self.U[2] = self.CE
        wABC_c = self._decode(2, self.CE)                       # words (A, B, C) of the compact representatives
        for S in (0, 1):
            P = np.zeros(self.nexp[S], np.int32)
            for p in range(P2):
                nrow, M = int(NROW[p]), int(self.M[S][p])
                if not nrow or not M: continue
                base = int(self.BASE[S][p]); e = np.arange(base, base+nrow*M, dtype=np.int64)
                P[base:base+nrow*M] = self.cidx_entry[self._entry(2, *self._decode(S, e))]
            self.P[S] = P; self.U[S] = self._entry(S, *wABC_c).astype(np.int32)
        self.rep_words = wABC_c
        log(f'pack/unpack tables {time.perf_counter()-t0:.1f} s'); self.setup_seconds = time.perf_counter()-t0

    def _masks(self):
        """Pair operators: bonds between the two active sublattices of each layout, as masks on (lo | hi << Nc)."""
        cl, Nc = self.cl, self.Nc
        self.MASK = []
        for S in range(3):
            S1, S2 = (S+1) % 3, (S+2) % 3; ms = []
            for a, b in cl.bonds(1):
                sa, sb = a//Nc, b//Nc
                if {sa, sb} == {S1, S2}:
                    i1, i2 = (a, b) if sa == S1 else (b, a)
                    ms.append((1 << (i1-S1*Nc)) | (1 << (Nc+i2-S2*Nc)))
            self.MASK.append(np.array(ms, np.int64))
        assert sum(len(m) for m in self.MASK) == len(cl.bonds(1))

    def _entry(self, S, wA, wB, wC):
        """Layout-S entry index of the states with sublattice words (wA, wB, wC): bring the spectator word to its representative."""
        ws = (wA, wB, wC); S1, S2 = (S+1) % 3, (S+2) % 3; full = self.full
        g, f, r = self.GI[S][ws[S]], self.GF[S][ws[S]], self.REP[S][ws[S]]
        v1 = self.GT[S1][g, ws[S1]] ^ (full*f); v2 = self.GT[S2][g, ws[S2]] ^ (full*f); p = self.half-self.pc[r]
        return self.BASE[S][p] + (self.OFFT[p, v2]+self.IDX[v1])*self.M[S][p] + self.COL[S][r]

    def _decode(self, S, e):
        """Sublattice words (wA, wB, wC) of layout-S entries e."""
        e = np.asarray(e, np.int64); p = np.searchsorted(self.BASE[S], e, side='right')-1
        out = [np.zeros(len(e), np.int64) for _ in range(3)]; S1, S2 = (S+1) % 3, (S+2) % 3
        for q in np.unique(p):
            m = p == q; M = int(self.M[S][q]); loc = e[m]-int(self.BASE[S][q]); w = self.W[q][loc//M]
            out[S1][m] = w & self.full; out[S2][m] = w >> self.Nc; out[S][m] = self.cols[S][q][loc % M]
        return out

    # ------------------------------------------------------------------ numpy product (reference, small clusters)
    def pair_np(self, S, X):
        Y = np.zeros_like(X); Nc, full = self.Nc, self.full
        for p in range(self.P2):
            nrow, M = int(self.NROW[p]), int(self.M[S][p])
            if not nrow or not M: continue
            b0 = int(self.BASE[S][p]); x = X[b0:b0+nrow*M].reshape(nrow, M); y = np.zeros_like(x); w = self.W[p]
            anti_n = np.zeros(nrow, np.int64)
            for m in self.MASK[S]:
                t = w & m; a = (t != 0) & (t != m); v = w[a] ^ m
                y[a] += 0.5*self.J*x[self.OFFT[p][v >> Nc]+self.IDX[v & full]]; anti_n += a
            y += (0.25*self.J*(len(self.MASK[S])-2*anti_n))[:, None]*x
            Y[b0:b0+nrow*M] = y.ravel()
        return Y

    def matvec_np(self, x):
        xs = x/self.sqrtn; acc = np.zeros_like(x)
        for S in range(3):
            acc += self.pair_np(S, xs[self.P[S]])[self.U[S]]
        return acc*self.sqrtn

    def matvec_full(self, x):
        """The same product through the full S_z = 0 space (no layouts): for checking."""
        N, Nc, full = self.N, self.Nc, self.full
        s = np.arange(1 << N, dtype=np.int64); cnt = np.zeros(1 << N, np.int8)
        for i in range(N): cnt += ((s >> i) & 1).astype(np.int8)
        s = s[cnt == N//2]; del cnt
        psi = (x/self.sqrtn)[self.cidx_entry[self._entry(2, s & full, (s >> Nc) & full, s >> (2*Nc))]]
        out = np.zeros_like(psi)
        for a, b in self.cl.bonds(1):
            anti = ((s >> a) ^ (s >> b)) & 1 == 1
            out += np.where(anti, -0.25, 0.25)*self.J*psi
            out[anti] += 0.5*self.J*psi[np.searchsorted(s, s[anti] ^ ((1 << a) | (1 << b)))]
        wA, wB, wC = self.rep_words; sr = wA | (wB << Nc) | (wC << (2*Nc))
        return out[np.searchsorted(s, sr)]*self.sqrtn

    # ------------------------------------------------------------------ GPU product
    def to_gpu(self):
        import cupy as cp
        self.cp = cp; self.kern = cp.RawKernel(KERNEL, 'pair')
        self.gP = [cp.asarray(p) for p in self.P]; self.gU = [cp.asarray(u) for u in self.U]
        self.gsq = cp.asarray(self.sqrtn); self.gisq = 1.0/self.gsq
        self.gW = [cp.asarray(w.astype(np.uint32)) for w in self.W]; self.gOFF = [cp.asarray(o.astype(np.int32)) for o in self.OFFT]
        self.gIDX = cp.asarray(self.IDX.astype(np.int32)); self.gMASK = [cp.asarray(m.astype(np.uint32)) for m in self.MASK]
        n = max(self.nexp); self.gX = cp.empty(n, cp.float64); self.gY = cp.empty(n, cp.float64)
        self.gxs = cp.empty(self.dim, cp.float64); self.times = dict(pack=0.0, pair=0.0, unpack=0.0, scale=0.0)

    def matvec_gpu(self, x, y, timed=False):
        cp = self.cp; sync = cp.cuda.Stream.null.synchronize; T = self.times
        def tick(key, t):
            if timed: sync(); T[key] += time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); cp.multiply(x, self.gisq, out=self.gxs); y.fill(0.0); t = tick('scale', t)
        for S in range(3):
            n = self.nexp[S]; X, Y = self.gX[:n], self.gY[:n]
            cp.take(self.gxs, self.gP[S], out=X); t = tick('pack', t)
            for p in range(self.P2):
                nrow, M = int(self.NROW[p]), int(self.M[S][p])
                if not nrow or not M: continue
                b0 = int(self.BASE[S][p]); cnt = nrow*M
                self.kern(((cnt+255)//256,), (256,), (X[b0:b0+cnt], Y[b0:b0+cnt], self.gW[p], self.gOFF[p], self.gIDX, self.gMASK[S],
                          np.int32(len(self.MASK[S])), np.int32(M), np.int64(cnt), np.int32(self.Nc), np.float64(self.J)))
            t = tick('pair', t)
            y += cp.take(Y, self.gU[S]); t = tick('unpack', t)
        y *= self.gsq; tick('scale', t)

def lanczos_gpu(mv, dim, cp, tol=1e-11, maxit=400, seed=42):
    v = cp.asarray(np.random.default_rng(seed).standard_normal(dim)); v /= cp.linalg.norm(v); vp = cp.zeros_like(v); w = cp.empty_like(v)
    al, be, E, beta = [], [], None, 0.0
    for it in range(1, maxit+1):
        mv(v, w); a = float(cp.dot(v, w)); w -= a*v; w -= beta*vp; beta = float(cp.linalg.norm(w)); al.append(a)
        e = float(np.linalg.eigvalsh(np.diag(al)+np.diag(be, 1)+np.diag(be, -1))[0]) if it > 1 else a
        if E is not None and abs(e-E) < tol*abs(e): return e, it
        E = e; be.append(beta); vp, v = v, w/beta; w = cp.empty_like(v)
    return E, maxit

if __name__ == '__main__':
    mode = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; A1, A2 = (a[0], a[1]), (a[2], a[3])
    say = lambda *s: print(*s, flush=True)
    lay = Layout3(A1, A2, log=say)
    info = dict(cluster=a, N=lay.N, dim=lay.dim, expanded=lay.nexp, group_order=2*lay.nG, setup_seconds=lay.setup_seconds,
                columns_at_half=[int(m[lay.Nc]) for m in lay.M])
    if mode == 'check':
        x = np.random.default_rng(1).standard_normal(lay.dim); y1 = lay.matvec_np(x); y2 = lay.matvec_full(x)
        info.update(rel_diff_layouts_vs_full_space=float(np.linalg.norm(y1-y2)/np.linalg.norm(y2)), symmetric=float(abs(x @ y1 - (lay.matvec_np(y1) @ x)/1.0)) if False else None)
        say(json.dumps(info))
    else:
        import cupy as cp
        lay.to_gpu(); sync = cp.cuda.Stream.null.synchronize
        x = cp.asarray(np.random.default_rng(1).standard_normal(lay.dim)); y = cp.empty_like(x)
        if lay.dim < 3e7:
            info['rel_diff_gpu_vs_numpy'] = float(np.linalg.norm(cp.asnumpy(lay.matvec_gpu(x, y) or y)-lay.matvec_np(cp.asnumpy(x)))/float(cp.linalg.norm(y)))
        lay.matvec_gpu(x, y); sync(); best = 1e9
        for _ in range(4):
            sync(); t = time.perf_counter(); lay.matvec_gpu(x, y); sync(); best = min(best, time.perf_counter()-t)
        for k in lay.times: lay.times[k] = 0.0
        for _ in range(3): lay.matvec_gpu(x, y, timed=True)
        info.update(matvec_seconds=best, phases_seconds={k: v/3 for k, v in lay.times.items()}, device_gib=cp.get_default_memory_pool().total_bytes()/2**30)
        t = time.perf_counter(); E, it = lanczos_gpu(lay.matvec_gpu, lay.dim, cp); info.update(E=E, iterations=it, lanczos_seconds=time.perf_counter()-t)
        say(json.dumps(info))
        if len(sys.argv) > 3 and sys.argv[3] == 'baseline':
            del lay, x, y; cp.get_default_memory_pool().free_all_blocks()
            import edc_sub
            cl = L.LatticeCluster('kagome', A1, A2)
            for name, stored in (('on_the_fly', False), ('stored', True)):
                t = time.perf_counter(); e = edc_sub.SubEngine(cl.heisenberg(1.0), cl.N//2, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored=stored)
                setup = time.perf_counter()-t; mv = e.time_matvec(); E, it, tl = e.ground_energy(tol=1e-11)
                say(json.dumps(dict(baseline=name, dim=e.dim, group_order=e.group_order, real=e.real, setup_seconds=setup, matvec_seconds=mv,
                                    E=E, iterations=it, lanczos_seconds=tl, device_gib=getattr(e, 'device_gib', None), stored=bool(getattr(e, '_st', None)))))
                del e; cp.get_default_memory_pool().free_all_blocks()
