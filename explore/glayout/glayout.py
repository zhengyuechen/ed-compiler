#!/usr/bin/env python3
"""The three-layout product for EVERY symmetry block of a kagome cluster (prototype).

edc.ed.layout3.py covers clusters whose symmetry operations keep each sublattice, at k = 0 in the trivial irrep, with J1.
Here: any momentum, any one-dimensional irrep (complex characters), spin flip, any S_z, J1 and J2, and groups whose
operations exchange the sublattices (C6, C3, mirrors).

Idea.  H = sum_S H_S, H_S = the bonds that leave sublattice S untouched (S = spectator).  The group G of the block
permutes the sublattices.  Take one spectator S per G-orbit of sublattices, K_S = the operations that map S onto itself,
and one operation d_T per sublattice T of the orbit that brings T onto S.  For a vector psi of the block
(psi(g s) = chi(g)^* psi(s)):
        (H psi)(r) = sum_S sum_T chi(d_T) (H_S psi)(d_T r).
So only the layouts of the orbit representatives are needed.  Layout S holds psi on the states whose S-word is the
minimum of its K_S-orbit, all words of the other two sublattices; H_S acts on every spectator column in the same way
(the pair operator of edc.ed.layout3, here with a coupling per bond).  One product:
  expand   every layout entry reads its compact row (one gather, one phase);
  pair     the pair operator, column by column;
  fold     every compact row reads one layout entry per sublattice of the orbit (one to three gathers, a phase each).
This version stores the two conversions as index tables (4 bytes + 1 phase byte per entry); they are built from tables
of 2^(N/3) entries, in chunks, with numpy or cupy.

Compact basis: the home layout is the first one; of the home entries of a G-orbit the one with the smallest index is
the representative; orbits on whose stabiliser the character is not 1 are left out.
"""
import sys, os, time, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

KERNELS = r'''
#include <cupy/complex.cuh>
typedef TYPE T;
extern "C" __global__ void pair(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JB, int nb, int M, long long n, int Nc, double dsum) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int w = W[r], lom = (1u << Nc) - 1u; T acc = 0.0; double d = dsum;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = w & m;
        if (t && t != m) { d -= 0.5 * JB[b]; unsigned int v = w ^ m; long long rr = (long long)OFF[v >> Nc] + IDX[v & lom]; acc += JB[b] * X[rr * M + col]; }
    }
    Y[i] = d * X[i] + 0.5 * acc;
}
extern "C" __global__ void expand(const T* xs, T* X, const int* P, const unsigned char* PC, const T* PH, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    X[i] = PH[PC[i]] * xs[P[i]];
}
extern "C" __global__ void fold(const T* Y, T* acc, const int* F, const unsigned char* FC, const T* PH, long long n) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    acc[r] += PH[FC[r]] * Y[F[r]];
}
'''


class Lay:
    pass


class GLayout:
    def __init__(self, cl, nup, k, irrep='X0', flip=0, allowed=None, J=(1.0,), xp=np, chunk=1 << 22, log=lambda *a: None):
        t0 = time.perf_counter(); self.xp = xp; self.cl = cl; N, Nc = cl.N, cl.Nc; self.N, self.Nc, self.nup = N, Nc, nup
        assert cl.nb == 3 and N == 3*Nc and Nc <= 15
        NW = 1 << Nc; full = NW-1; self.NW, self.full, self.chunk = NW, full, chunk
        perms, chars, ops = cl.group(k, irrep, allowed=allowed)
        perms = np.array(perms, np.int64); chars = np.array(chars, complex); ng0 = len(perms)
        assert (perms[0] == np.arange(N)).all() and flip in (0, 1, -1) and (not flip or 2*nup == N)
        nf = 2 if flip else 1; nG = ng0*nf; self.nf, self.nG = nf, nG
        ch = np.array([chars[g//nf]*(float(flip) if (g % nf) else 1.0) for g in range(nG)])
        M = next(m for m in range(1, 257) if np.abs(ch**m-1).max() < 1e-8); self.Mroot = M
        mcode = np.round(np.angle(ch)/(2*np.pi)*M).astype(np.int64) % M
        assert np.abs(np.exp(2j*np.pi*mcode/M)-ch).max() < 1e-8
        self.real = M <= 2; PH = np.exp(2j*np.pi*np.arange(M)/M); self.PH = PH.real.copy() if self.real else PH
        self.dtype = np.float64 if self.real else np.complex128
        # action of the operations on sublattice words
        words = np.arange(NW, dtype=np.int64)
        PI = np.array([[perms[g, S*Nc]//Nc for S in range(3)] for g in range(ng0)])
        assert all(((perms[g, S*Nc:(S+1)*Nc]//Nc) == PI[g, S]).all() for g in range(ng0) for S in range(3)), 'an operation splits a sublattice'
        SRC = np.zeros((ng0, 3), np.int64); WTT = np.zeros((ng0, 3, NW), np.int64)
        for g in range(ng0):
            for S in range(3):
                T = PI[g, S]; SRC[g, T] = S; img = np.zeros(NW, np.int64)
                for c in range(Nc):
                    img |= ((words >> c) & 1) << (perms[g, S*Nc+c]-T*Nc)
                WTT[g, T] = img
        self._SRC = SRC; self.SRC = xp.asarray(SRC); self.WTT = xp.asarray(WTT.reshape(-1)); self.mcode = xp.asarray(mcode)
        # ranks
        pc = np.zeros(NW, np.int64)
        for c in range(Nc):
            pc += (words >> c) & 1
        IDX = np.zeros(NW, np.int64); LOWS = []
        for n in range(Nc+1):
            m = pc == n; IDX[m] = np.arange(int(m.sum())); LOWS.append(words[m])
        comb = np.array([math.comb(Nc, n) for n in range(Nc+1)], np.int64); P2 = 2*Nc+1; self.P2 = P2
        OFFT = np.zeros((P2, NW), np.int64); NROW = np.zeros(P2, np.int64); W = []
        for n2 in range(P2):
            nlo = n2-pc; ok = (nlo >= 0) & (nlo <= Nc); c = np.where(ok, comb[np.clip(nlo, 0, Nc)], 0)
            OFFT[n2] = np.concatenate([[0], np.cumsum(c)[:-1]]); NROW[n2] = c.sum()
            W.append(np.concatenate([LOWS[n2-pc[h]] | (h << Nc) for h in range(NW) if ok[h]]) if NROW[n2] else np.zeros(0, np.int64))
        self._pc, self._NROW, self._W, self._OFFT, self._IDX = pc, NROW, W, OFFT, IDX
        self.pc = xp.asarray(pc); self.IDX = xp.asarray(IDX); self.OFFT = xp.asarray(OFFT.reshape(-1))
        self.WCAT = xp.asarray(np.concatenate(W)); self.WOFF = xp.asarray(np.concatenate([[0], np.cumsum([len(w) for w in W])]))
        # one layout per orbit of sublattices
        bonds = []
        for shell, Jv in enumerate(J, start=1):
            if Jv:
                for a, b in cl.bonds(shell):
                    assert a//Nc != b//Nc, 'a bond inside one sublattice: not written'
                    bonds.append((a, b, float(Jv)))
        self.nbonds = len(bonds); seen = set(); self.lays = []; nb_cov = 0
        for S in range(3):
            if S in seen:
                continue
            orbit = sorted(set(PI[:, S].tolist())); seen |= set(orbit)
            lay = Lay(); lay.S, lay.S1, lay.S2 = S, (S+1) % 3, (S+2) % 3; lay.orbit = orbit
            K = [g for g in range(nG) if PI[g//nf, S] == S]; assert K[0] == 0
            lay.D = [next(g0*nf for g0 in range(ng0) if PI[g0, T] == S) for T in orbit]; lay.nK = len(K)
            imgs = np.array([WTT[g//nf, S] ^ (full*(g % nf)) for g in K])
            best = np.full(NW, 1 << 40, np.int64); kel = np.zeros(NW, np.int64)
            for g, img in zip(K, imgs):
                m = img < best; best[m] = img[m]; kel[m] = g
            reps = np.unique(best); fixed = imgs[:, reps] == reps[None, :]
            smax = int(fixed.sum(axis=0).max()); STABN = np.ones(NW, np.int64); STABL = np.zeros((NW, smax), np.int64)
            Ka = np.array(K)
            for j, r in enumerate(reps):
                st = Ka[fixed[:, j]]; STABN[r] = len(st); STABL[r, :len(st)] = st
            COL = np.zeros(NW, np.int64); Mc = np.zeros(P2, np.int64); cols = []
            for n2 in range(P2):
                c = reps[pc[reps] == nup-n2] if 0 <= nup-n2 <= Nc else np.zeros(0, np.int64)
                cols.append(c); Mc[n2] = len(c); COL[c] = np.arange(len(c))
            BASE = np.concatenate([[0], np.cumsum(NROW*Mc)]); lay.nexp = int(BASE[-1]); assert lay.nexp < 2**31
            lay._Mc, lay._BASE, lay._cols = Mc, BASE, cols
            lay.REP, lay.KEL, lay.STABN, lay.STABL, lay.smax = xp.asarray(best), xp.asarray(kel), xp.asarray(STABN), xp.asarray(STABL), smax
            lay.COL, lay.Mc, lay.BASE = xp.asarray(COL), xp.asarray(Mc), xp.asarray(BASE)
            lay.COLS = xp.asarray(np.concatenate(cols) if lay.nexp else np.zeros(1, np.int64))
            lay.COFF = xp.asarray(np.concatenate([[0], np.cumsum([len(c) for c in cols])]))
            ms, js = [], []
            for a, b, Jv in bonds:
                sa, sb = a//Nc, b//Nc
                if {sa, sb} == {lay.S1, lay.S2}:
                    i1, i2 = (a, b) if sa == lay.S1 else (b, a)
                    ms.append((1 << (i1-lay.S1*Nc)) | (1 << (Nc+i2-lay.S2*Nc))); js.append(Jv)
            lay.MASK = np.array(ms, np.int64); lay.JB = np.array(js, np.float64); nb_cov += len(ms)*len(orbit)
            self.lays.append(lay)
        assert nb_cov == len(bonds), 'the images of the layouts do not cover every bond once'
        self.home = self.lays[0]; H = self.home
        log(f'tables {time.perf_counter()-t0:.1f} s; layouts ' + ', '.join(f'S={l.S} (orbit {len(l.orbit)}, |K| {l.nK}): {l.nexp:,d}' for l in self.lays))
        # compact basis from the home layout
        E0 = H.nexp; m0 = xp.zeros(E0, np.int32); c0 = xp.zeros(E0, np.uint8); ok = xp.zeros(E0, bool); sg = xp.zeros(E0, np.uint16)
        for a in range(0, E0, chunk):
            e = xp.arange(a, min(a+chunk, E0), dtype=np.int64); m, code, cnt, bad = self.canon(self.decode(H, e))
            m0[a:a+len(e)] = m; c0[a:a+len(e)] = code; ok[a:a+len(e)] = (m == e) & ~bad; sg[a:a+len(e)] = cnt
        cid = xp.cumsum(ok, dtype=np.int64)-1; dim = int(cid[-1])+1 if E0 else 0; self.dim = dim
        assert dim < 2**31-1
        cid = xp.where(ok, cid, dim).astype(np.int32)                       # dim = the row of the appended zero
        self.CE = xp.flatnonzero(ok); self.sqs = xp.sqrt(sg[self.CE].astype(np.float64))
        H.P = cid[m0]; H.PC = c0; del m0, ok, sg
        log(f'compact basis {time.perf_counter()-t0:.1f} s; dimension {dim:,d}')
        for lay in self.lays[1:]:
            E = lay.nexp; lay.P = xp.zeros(E, np.int32); lay.PC = xp.zeros(E, np.uint8)
            for a in range(0, E, chunk):
                e = xp.arange(a, min(a+chunk, E), dtype=np.int64); m, code, cnt, bad = self.canon(self.decode(lay, e))
                lay.P[a:a+len(e)] = cid[m]; lay.PC[a:a+len(e)] = code
        del cid
        # fold tables
        for lay in self.lays:
            lay.F = [xp.zeros(dim, np.int32) for _ in lay.D]; lay.FC = [xp.zeros(dim, np.uint8) for _ in lay.D]
        for a in range(0, dim, chunk):
            w = self.decode(H, self.CE[a:a+chunk])
            for lay in self.lays:
                for i, d in enumerate(lay.D):
                    u = self.apply(d, w); kel = lay.KEL[u[lay.S]]; v = self.apply_var(kel, u)
                    lay.F[i][a:a+chunk] = self.entry(lay, v); lay.FC[i][a:a+chunk] = (int(mcode[d]) + self.mcode[kel]) % M
        self.setup_seconds = time.perf_counter()-t0
        self.table_bytes = sum(int(l.P.nbytes+l.PC.nbytes+sum(f.nbytes for f in l.F)+sum(f.nbytes for f in l.FC)) for l in self.lays)
        log(f'conversion tables {self.setup_seconds:.1f} s; {self.table_bytes/2**30:.2f} GiB, {self.table_bytes/max(dim, 1):.1f} bytes per row')

    # ------------------------------------------------------------------ group action on (wA, wB, wC)
    def apply(self, g, w):
        g0, f = divmod(int(g), self.nf); NW = self.NW
        return [self.WTT[(g0*3+T)*NW + w[int(self._SRC[g0, T])]] ^ (self.full*f) for T in range(3)]

    def apply_var(self, g, w):
        xp = self.xp; g0 = g//self.nf; fl = (g % self.nf)*self.full; ws = xp.stack(w); ar = xp.arange(len(g)); NW = self.NW
        return [self.WTT[(g0*3+T)*NW + ws[self.SRC[g0, T], ar]] ^ fl for T in range(3)]

    def entry(self, lay, v):
        rep = v[lay.S]; n2 = self.nup-self.pc[rep]
        return lay.BASE[n2] + (self.OFFT[n2*self.NW + v[lay.S2]] + self.IDX[v[lay.S1]])*lay.Mc[n2] + lay.COL[rep]

    def decode(self, lay, e):
        xp = self.xp; n2 = xp.searchsorted(lay.BASE, e, side='right')-1; loc = e-lay.BASE[n2]; Mc = lay.Mc[n2]; row = loc//Mc
        w = self.WCAT[self.WOFF[n2]+row]; out = [None]*3
        out[lay.S1] = w & self.full; out[lay.S2] = w >> self.Nc; out[lay.S] = lay.COLS[lay.COFF[n2]+(loc-row*Mc)]
        return out

    def canon(self, w):
        """Home entry of the representative of the orbit of each state, the phase code of an operation that reaches it,
        the number of operations that do, and whether two of them differ in their character (no state of this block)."""
        xp = self.xp; H = self.home; n = len(w[0]); M = self.Mroot
        best = xp.full(n, 1 << 62, np.int64); bcode = xp.zeros(n, np.int64); cnt = xp.zeros(n, np.int64); bad = xp.zeros(n, bool)

        def upd(idx, e, code):
            b, bc, ct, bd = (best, bcode, cnt, bad) if idx is None else (best[idx], bcode[idx], cnt[idx], bad[idx])
            lt = e < b; eq = e == b
            nb_ = xp.where(lt, e, b); nc = xp.where(lt, code, bc); nt = xp.where(lt, 1, ct+eq); nd = xp.where(lt, False, bd | (eq & (code != bc)))
            if idx is None:
                best[:] = nb_; bcode[:] = nc; cnt[:] = nt; bad[:] = nd
            else:
                best[idx] = nb_; bcode[idx] = nc; cnt[idx] = nt; bad[idx] = nd

        for d in H.D:
            u = self.apply(d, w); rep = H.REP[u[H.S]]; kel = H.KEL[u[H.S]]; v = self.apply_var(kel, u)
            code = (int(self.mcode[d]) + self.mcode[kel]) % M
            upd(None, self.entry(H, v), code)
            sn = H.STABN[rep]
            for i in range(1, H.smax):
                idx = xp.flatnonzero(sn > i)
                if len(idx) == 0:
                    break
                h = H.STABL[rep[idx], i]; vv = self.apply_var(h, [x[idx] for x in v])
                upd(idx, self.entry(H, vv), (code[idx] + self.mcode[h]) % M)
        return best, bcode, cnt, bad

    # ------------------------------------------------------------------ numpy product (reference)
    def pair_np(self, lay, X):
        Y = np.zeros_like(X); Nc, full = self.Nc, self.full
        for n2 in range(self.P2):
            nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
            if not nrow or not Mc:
                continue
            b0 = int(lay._BASE[n2]); x = X[b0:b0+nrow*Mc].reshape(nrow, Mc); y = np.zeros_like(x); w = self._W[n2]
            d = np.full(nrow, 0.25*lay.JB.sum())
            for m, Jv in zip(lay.MASK, lay.JB):
                t = w & m; a = (t != 0) & (t != m); v = w[a] ^ m
                y[a] += 0.5*Jv*x[self._OFFT[n2][v >> Nc]+self._IDX[v & full]]; d[a] -= 0.5*Jv
            Y[b0:b0+nrow*Mc] = (y + d[:, None]*x).ravel()
        return Y

    def matvec_np(self, x):
        xs = np.concatenate([x*self.sqs, [0.0]]).astype(self.dtype); acc = np.zeros(self.dim, self.dtype)
        for lay in self.lays:
            Y = self.pair_np(lay, self.PH[lay.PC]*xs[lay.P])
            for F, FC in zip(lay.F, lay.FC):
                acc += self.PH[FC]*Y[F]
        return acc/self.sqs

    def dense(self):
        Hm = np.zeros((self.dim, self.dim), self.dtype)
        for j in range(self.dim):
            e = np.zeros(self.dim, self.dtype); e[j] = 1.0; Hm[:, j] = self.matvec_np(e)
        return Hm

    # ------------------------------------------------------------------ GPU product
    def to_gpu(self):
        import cupy as cp
        assert self.xp is cp, 'build with xp=cupy'
        mod = cp.RawModule(code=KERNELS.replace('TYPE', 'double' if self.real else 'complex<double>'), options=('-std=c++17',))
        self.kp, self.ke, self.kf = mod.get_function('pair'), mod.get_function('expand'), mod.get_function('fold')
        self.gW = [cp.asarray(w.astype(np.uint32)) for w in self._W]; self.gOFF = [cp.asarray(o.astype(np.int32)) for o in self._OFFT]
        self.gIDX = cp.asarray(self._IDX.astype(np.int32)); self.gPH = cp.asarray(self.PH.astype(self.dtype))
        for lay in self.lays:
            lay.gMASK = cp.asarray(lay.MASK.astype(np.uint32)); lay.gJB = cp.asarray(lay.JB)
        n = max(l.nexp for l in self.lays); self.gX = cp.empty(n, self.dtype); self.gY = cp.empty(n, self.dtype)
        self.gxs = cp.zeros(self.dim+1, self.dtype); self.isq = 1.0/self.sqs
        self.times = dict(expand=0.0, pair=0.0, fold=0.0, scale=0.0)

    def matvec_gpu(self, x, y, timed=False):
        cp = self.xp; sync = cp.cuda.Stream.null.synchronize; T = self.times; Nc = np.int32(self.Nc)

        def tick(key, t):
            if timed:
                sync(); T[key] += time.perf_counter()-t
            return time.perf_counter()
        t = time.perf_counter(); cp.multiply(x, self.sqs, out=self.gxs[:self.dim]); y.fill(0.0); t = tick('scale', t)
        for lay in self.lays:
            n = lay.nexp; X, Y = self.gX[:n], self.gY[:n]
            self.ke(((n+255)//256,), (256,), (self.gxs, X, lay.P, lay.PC, self.gPH, np.int64(n))); t = tick('expand', t)
            for n2 in range(self.P2):
                nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                if not nrow or not Mc:
                    continue
                b0 = int(lay._BASE[n2]); cnt = nrow*Mc
                self.kp(((cnt+255)//256,), (256,), (X[b0:b0+cnt], Y[b0:b0+cnt], self.gW[n2], self.gOFF[n2], self.gIDX, lay.gMASK, lay.gJB,
                        np.int32(len(lay.MASK)), np.int32(Mc), np.int64(cnt), Nc, np.float64(0.25*lay.JB.sum())))
            t = tick('pair', t)
            for F, FC in zip(lay.F, lay.FC):
                self.kf(((self.dim+255)//256,), (256,), (Y, y, F, FC, self.gPH, np.int64(self.dim)))
            t = tick('fold', t)
        y *= self.isq; tick('scale', t)


def lanczos(mv, dim, xp, dtype, tol=1e-12, maxit=1000, seed=42):
    """Lowest level by the three-term recurrence (real or complex vectors); mv(x, y) writes H x into y."""
    rng = np.random.default_rng(seed); v0 = rng.standard_normal(dim).astype(dtype)
    if dtype == np.complex128:
        v0 = v0 + 1j*rng.standard_normal(dim)
    v = xp.asarray(v0); v /= xp.linalg.norm(v); vp = xp.zeros_like(v); w = xp.empty_like(v); al, be, E, beta = [], [], None, 0.0
    for it in range(1, maxit+1):
        mv(v, w); a = float(xp.vdot(v, w).real); w -= a*v; w -= beta*vp; beta = float(xp.linalg.norm(w)); al.append(a)
        e = float(np.linalg.eigvalsh(np.diag(al)+np.diag(be, 1)+np.diag(be, -1))[0]) if it > 1 else a
        if E is not None and abs(e-E) < tol*max(abs(e), 1.0):
            return e, it
        E = e; be.append(beta); vp, v, w = v, w/beta, vp
    return E, maxit
