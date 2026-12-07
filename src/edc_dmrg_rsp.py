#!/usr/bin/env python3
"""Real-space parallel layer DMRG on several GPUs (prototype, branch mgpu-dmrg, 2026-11-30).

The scheme is that of Stoudenmire and White, PRB 87, 155137 (2013), arXiv:1301.3494, written for the single-layer
DMRG with subspace expansion of the U(1) GPU engines (edc_dmrg_sharedslab = dmrg-shared-slab, the production default,
and its subclasses).  The chain of layers is cut at p - 1 bonds b_1 < ... < b_{p-1}; rank k (one process, one GPU)
owns the layers [b_k, b_{k+1}) and sweeps them with the unchanged engine.  Ranks talk only at the cut bonds, with
edc_link (CUDA IPC on one node).

State.  At a cut bond b the wavefunction is Psi_L V Psi_R with V = Lambda^-1, Lambda the Schmidt values of bond b at
the last update of that bond.  The left rank sees Psi_L with a frozen right environment R[b], the right rank Psi_R with
a frozen left environment L[b]; neither changes the basis of bond b while sweeping its own layers.

Sweep pattern (SW Fig. 4).  Even ranks start at the right end of their block, odd ranks at the left end.  Phase A:
even ranks sweep left, odd ranks sweep right; then the pairs (odd k-1, even k) meet at b_k (k even).  Phase B: the
other direction; the pairs (even k-1, odd k) meet at b_k (k odd).  One phase pair = one parallel sweep.

Boundary step at a cut bond b (all of it on the right rank Rr; the left rank Lr waits):
  1. Lr has just solved its last layer b-1 (centre C_{b-1}); it sends C_{b-1}, the dimensions of bond b-1 and L[b-1].
  2. Merge (SW Eq. 5): Rr installs layer b-1, scales its own centre C_b by V row by row, and runs the engine's
     move_right(b-1) (factorisation with the sweep's expansion): A_{b-1} left-orthonormal, M[b] = Cm V C_b, L[b] grown.
  3. Rr solves layer b with the exact environments L[b] (from A_0..A_{b-1}) and R[b+1] (its own right-orthonormal
     layers): one ordinary single-layer DMRG step on a consistent MPS, so its energy is variational.  V enters only the
     starting vector of this solve.
  4. Split: Psi_b^T = U s Vh per label, all singular values kept (bond b keeps its dimensions).  B_b = U^T, Lambda = s,
     G = A_{b-1} Vh^T (left-orthonormal).  Rr keeps the centre Lambda B_b, L[b] grown from G, R[b] grown from B_b and
     V = Lambda^-1; Lr gets the centre G Lambda of layer b-1 and R[b].
Choose the cut bonds so that layer b (solved on the critical path) is a cheap layer (kagome: a single layer of c spins).

Start.  Every rank runs the same serial setup (bit-identical on identical cards; checked by a digest at the end): the
engine's random start, then schedule entry 0 (the D/4 warm-up) as a rightward half sweep and a leftward half sweep in
which the move across every cut bond is replaced by the split above.  Each rank keeps its block at the moment the
pattern needs it: even ranks right after the split at their right cut bond (centre G Lambda at b-1), odd ranks right
after the split at their left cut bond (centre Lambda B_b).  An even rank k >= 2 kept its block before the split at its
left cut bond b_k, so its first layer is rotated into that split's basis (A_b -> Vh A_b) and it takes L[b_k] from G.
The remaining schedule entries (D/2 warm-up, then the sweeps at D) run in parallel, one parallel sweep per entry.

    eng, rows = serial(model, D, nup, K, cls)                    one GPU, eg.run's schedule, every solve recorded
    seg = Segment(eng, rank, bounds, left_link, right_link); seg.run(schedule)     one rank of a parallel run

Nearest-neighbour couplings only (like the GPU engines it drives).  Not for production: see the README of
bench/dmrg/gpu/mgpu for what was measured."""
import time, hashlib
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_dmrg_gpu as eg
from edc_dmrg_devmove import _pdev

ENGINES = {'1slab': ('edc_dmrg_sharedslab', 'DMRGGPU3g1slab'), 'gr': ('edc_dmrg_groupedlog', 'DMRGGPU3gr'),
           '1slablutdev': ('edc_dmrg_gpu3g1slab_lut', 'DMRGGPU3g1slabLUTDev')}


def engine_class(name):
    import importlib
    mod, cls = ENGINES[name]
    return getattr(importlib.import_module(mod), cls)


def schedule(D, sweeps=None, tol=3e-5, alphas=None):
    """The schedule of edc_dmrg_gpu.run: warm-up at D/4 and D/2 (noise 1e-2), then the expansion and closing sweeps.
    alphas: replaces ed.ALPHAS (a sweep with expansion below 1e-6 uses the closing tolerance tol/30, as alpha = 0 does)."""
    alphas = list(ed.ALPHAS if alphas is None else alphas)
    alphas = alphas[:sweeps] if sweeps and sweeps <= len(alphas) else alphas + [0.0]*((sweeps or 0)-len(alphas))
    return ([(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)]
            + [(D, al, tol if al >= 1e-6 else tol/30, 0.0) for al in alphas])


class Rec:
    """Record of every layer solve and move (device-synchronised wall clock); the engine below runs unchanged."""
    def _rec(self):
        if not hasattr(self, 'solves_rec'):
            self.solves_rec = []; self.moves_rec = []; self.tag = ''
            if not hasattr(self, 't_origin'):
                self.t_origin = time.time()

    def solve(self, r, tol=1e-6, maxit=None):
        self._rec(); cp.cuda.Device().synchronize(); t = time.time(); p0 = self.stats['products']
        E = super().solve(r, tol, maxit); cp.cuda.Device().synchronize(); t1 = time.time()
        self.solves_rec.append(dict(sweep=int(getattr(self, 'sweep_no', 0)), tag=self.tag, layer=int(r), n=int(self.plan[r].size),
                                    products=int(self.stats['products']-p0), E=float(E), t0=t-self.t_origin, t1=t1-self.t_origin))
        return E

    def _mv(self, f, kind, r, *a):
        self._rec(); cp.cuda.Device().synchronize(); t = time.time(); f(r, *a); cp.cuda.Device().synchronize(); t1 = time.time()
        self.moves_rec.append(dict(sweep=int(getattr(self, 'sweep_no', 0)), tag=self.tag, kind=kind, layer=int(r), t0=t-self.t_origin, t1=t1-self.t_origin))

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        self._mv(super().move_right, 'R', r, Dmax, alpha, cutoff)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        self._mv(super().move_left, 'L', r, Dmax, alpha, cutoff)


def recorded(cls):
    return type('Rec_' + cls.__name__, (Rec, cls), dict(version=cls.version))


def serial(model, D, nup, K, cls, seed=0, sweeps=None, tol=3e-5, log=print, after=None, deadline=None, alphas=None):
    """One GPU, edc_dmrg_gpu.run's schedule; the clock starts before the engine is built (as in a parallel run).
    after(eng, info) is called after every sweep; no sweep is started after `deadline` seconds."""
    T0 = time.time(); C = recorded(cls); eng = C(model, nup, K, seed=seed); eng.t_origin = T0; t_init = time.time()-T0; rows = []
    for sw, (Dw, al, tl, nz) in enumerate(schedule(D, sweeps, tol, alphas)):
        ts = time.time(); E = eng.sweep(Dw, al, tl, noise=nz); te = time.time()
        rows.append(dict(sweep=sw+1, D=Dw, alpha=al, E=float(E), seconds=te-ts, t=te-T0, largest_bond=int(max(eng.bond_sizes())),
                         pool_gib=float(getattr(eng, 'peak', 0))/2**30))
        if log:
            log(f'  sweep {sw+1:2d} D={Dw:5d} exp={al:.0e}: E = {E:.10f} | {te-ts:7.2f} s (t {te-T0:8.2f}) | bond {rows[-1]["largest_bond"]}', flush=True)
        if after:
            after(eng, dict(t_init=t_init, rows=rows))
        if deadline and te-T0 > deadline:
            log(f'  deadline {deadline} s reached after sweep {sw+1}', flush=True); break
    return eng, dict(t_init=t_init, rows=rows)


# ------------------------------------------------------------------ the two operations at a cut bond
class _MoveProduct(eg.Product):
    """The Product a move needs (layout change and slab kernels), with S^L and S^R in one block as in dmrg-shared-slab."""
    def _slabs(self, nl, nr):
        buf = cp.empty(max(nl, nr))
        return buf[:nl], buf[:nr]


def _labels(p, side):
    """(label, offset, rows, cols) of the M layout (side 'M') or the U layout (side 'U') of a plan."""
    if side == 'M':
        return [(i, int(p.Moff[i]), int(p.DL[i]), int(p.C[i])) for i in range(p.nL) if p.DL[i] and p.C[i]]
    return [(j, int(p.Uoff[j]), int(p.R[j]), int(p.DR[j])) for j in range(p.nR) if p.R[j] and p.DR[j]]


def split(eng, b):
    """Two-centre split of the solved layer b (eng._dev = (b, H, x)); eng.M[b-1] must be left-orthonormal and L[b-1],
    R[b+1] valid.  Returns the pieces; the engine's arrays of layers b-1, b and bonds b are NOT changed here, except
    the environments: eng.LH/GL/Q[b] := grown from G, eng.RH/GR/P[b] := grown from B_b."""
    rr, H, x = eng._dev; eng._dev = None; assert rr == b; md = eng.model; t0 = time.time()
    p = eng.plan[b]; pp = eng.plan[b-1]
    blocks = {i: cp.ascontiguousarray(x[o:o+m*c].reshape(m, c).T) for i, o, m, c in _labels(p, 'M')}
    del H
    res = eng._factor_all(blocks)
    for v in res.values():
        assert v[0] in ('host', 'devh'), 'split needs Vh explicitly (factor = host engines)'
    new = np.zeros_like(p.DL)
    for i, v in res.items():
        new[i] = len(v[1])                                             # every singular value kept: min(C_i, D_i)
    out, _ = eng._assemble(res, new, np.zeros_like(new))                  # out[i] = (U_k (C_i x k) on the device, None)
    old = p.DL.copy(); eng.bond[b].dims[:] = new
    p2 = ed.Plan(md, b, eng.bond[b], eng.bond[b+1]); pp2 = ed.Plan(md, b-1, eng.bond[b-1], eng.bond[b])
    B = cp.zeros(p2.size); cB = cp.zeros(p2.size); lam = {}; vinv = {}
    for i, (Uk, _) in out.items():
        s = np.asarray(res[i][1], dtype=np.float64)[:new[i]]; sd = cp.asarray(s)
        Bi = cp.ascontiguousarray(Uk.T); o = int(p2.Moff[i]); B[o:o+Bi.size] = Bi.ravel(); cB[o:o+Bi.size] = (sd[:, None]*Bi).ravel(); lam[int(i)] = s
    Up = _pdev(pp).m2u(eng.M[b-1]); GU = cp.zeros(pp2.size); cGU = cp.zeros(pp2.size)
    for i, v in res.items():
        k = int(new[i]); ro, Ri = int(pp.Uoff[i]), int(pp.R[i])
        if not k or not Ri:
            continue
        Vh = np.ascontiguousarray(v[-1][:k, :old[i]]); G = Up[ro:ro+Ri*int(old[i])].reshape(Ri, int(old[i])) @ cp.asarray(Vh.T)
        o = int(pp2.Uoff[i]); GU[o:o+G.size] = G.ravel(); cGU[o:o+G.size] = (G*cp.asarray(lam[int(i)])[None, :]).ravel()
    G = cp.zeros(pp2.size); _pdev(pp2).u2m_add(GU, G); cG = cp.zeros(pp2.size); _pdev(pp2).u2m_add(cGU, cG)
    cG /= cp.linalg.norm(cG); cB /= cp.linalg.norm(cB)
    vh = {int(i): np.ascontiguousarray(v[-1][:int(new[i]), :old[i]]) for i, v in res.items()}
    t1 = time.time()
    keepM = (eng.M[b-1], eng.M[b], eng.plan[b-1], eng.plan[b])
    eng.plan[b-1] = pp2; eng.M[b-1] = G; eng._grow_left(b-1)               # L[b] from G
    eng.plan[b] = p2; eng.M[b] = B; eng._grow_right(b)                     # R[b] from B_b
    eng.M[b-1], eng.M[b], eng.plan[b-1], eng.plan[b] = keepM
    cp.cuda.Device().synchronize()
    return dict(dims=new.copy(), old=old, plan_b=p2, plan_bm1=pp2, B=B, centre_b=cB, G=G, centre_bm1=cG, lam=lam, vh=vh,
                L=(eng.LH[b], eng.GL[b]), R=(eng.RH[b], eng.GR[b]), t_factor=t1-t0, t_env=time.time()-t1)


def inverse(lam, eps=1e-10):
    """V = Lambda^-1 per label, regularised: s / (s^2 + (eps s_max)^2)."""
    smax = max([float(np.max(s)) for s in lam.values() if len(s)] or [1.0]); e2 = (eps*smax)**2
    return {i: cp.asarray(s/(s*s+e2)) for i, s in lam.items()}


def merge(eng, b, C_left, dims_bm1, LH, GL, V, Dw, alpha):
    """SW merge at cut bond b on the right rank: install layer b-1 (centre C_left, left environment L[b-1]), scale the
    own centre of layer b by V, then the engine's move_right(b-1).  Afterwards M[b] is the merged start for solve(b)."""
    md = eng.model; eng.bond[b-1].dims[:] = dims_bm1
    pp = ed.Plan(md, b-1, eng.bond[b-1], eng.bond[b]); assert pp.size == C_left.size, (pp.size, C_left.size)
    eng.plan[b-1] = pp; eng.M[b-1] = C_left; eng.LH[b-1] = LH; eng.GL[b-1] = GL; eng.Q[b-1] = GL
    p = eng.plan[b]; Mb = eng.M[b].copy()
    for i, o, m, c in _labels(p, 'M'):
        if i in V:
            Mb[o:o+m*c] = (Mb[o:o+m*c].reshape(m, c)*V[i][:, None]).ravel()
        else:
            Mb[o:o+m*c] = 0.0
    eng.M[b] = Mb; H = _MoveProduct(eng, b-1, eng.prof); x = C_left/cp.linalg.norm(C_left); eng._dev = (b-1, H, x)
    eng.move_right(b-1, Dw, alpha)


# ------------------------------------------------------------------ one rank
class Segment:
    """Rank `rank` of a parallel run: layers [lo, hi) with lo = bounds[rank], hi = bounds[rank+1]; bounds = [0, b_1, ..,
    b_{p-1}, n].  left: edc_link Link to rank-1 (this rank is its rank 1), right: Link to rank+1 (this rank is rank 0)."""
    cut_sweep = False                  # True: at a cut, after the first solve of layer b, also move_left(b) with expansion,
                                       # solve layer b-1 and move_right(b-1) with expansion before the final solve of b, so that
                                       # bond b is enriched from both sides (the plain merge enriches it from the left only)
    lr_solve = True                    # False (with cut_sweep): the left rank sends its last layer unsolved; the cut solves it

    def __init__(self, eng, rank, bounds, left=None, right=None, log=print):
        self.eng = eng; self.rank = rank; self.bounds = list(bounds); self.p = len(bounds)-1; self.n = eng.n
        self.lo, self.hi = bounds[rank], bounds[rank+1]; self.left, self.right = left, right; self.V = None; self.logf = log
        self.steps = []; self.phases = []; self.digest = None
        assert bounds[0] == 0 and bounds[-1] == eng.n and all(bounds[k+1]-bounds[k] >= 2 for k in range(self.p))

    def log(self, *a):
        if self.logf:
            self.logf(f'[rank {self.rank} t {time.time()-self.eng.t_origin:8.2f}]', *a, flush=True)

    # ---- serial setup, identical on every rank
    def _snap(self, centre_layer, centre, L_lo, R_lo):
        """This rank's block as it is now.  Even ranks (centre at the right end) keep the left environments of their block
        and R[hi]; odd ranks (centre at the left end) keep L[lo] and the right environments; the rest is rebuilt while
        sweeping before it is read."""
        e = self.eng; lo, hi = self.lo, self.hi; even = self.rank % 2 == 0
        lset = range(lo, hi) if even else [lo]; rset = [hi] if even else range(lo+1, hi+1)
        s = dict(M={r: e.M[r] for r in range(lo, hi)}, plan={r: e.plan[r] for r in range(lo, hi)},
                 dims={r: e.bond[r].dims.copy() for r in range(lo, hi+1)},
                 LH={r: e.LH[r] for r in lset}, GL={r: e.GL[r] for r in lset},
                 RH={r: e.RH[r] for r in rset}, GR={r: e.GR[r] for r in rset})
        s['M'][centre_layer] = centre
        if L_lo is not None:
            s['LH'][lo], s['GL'][lo] = L_lo
        if R_lo is not None:
            s['RH'][lo], s['GR'][lo] = R_lo
        return s

    def setup(self, entry, before=()):
        """Schedule entry `entry` as the serial setup sweep (see the module text), after the ordinary serial sweeps of
        the entries in `before`.  Returns the setup energy."""
        e = self.eng; n = self.n
        for Dw, al, tl, nz in before:
            e.tag = 'serial'; e.sweep(Dw, al, tl, noise=nz)
        Dw, al, tl, nz = entry; cuts = self.bounds[1:-1]; even = self.rank % 2 == 0
        e.noise = nz; e.sweep_no = getattr(e, 'sweep_no', 0)+1; e.sweep_D = Dw; e.stats['truncation'] = 0.0; e.tag = 'setup'
        if not hasattr(e, 'reslog'):
            e.reslog = []
        for r in range(n-1):
            e.solve(r, tl); e.move_right(r, Dw, al)
        snap = None; lo, hi = self.lo, self.hi; E = None
        if even and hi == n:                                               # odd p: the last rank is even and starts at the chain end
            snap = self._snap(n-1, e.M[n-1], None, None)
        for r in range(n-1, cuts[0]-1, -1):
            E = e.solve(r, tl)
            if r not in cuts:
                e.move_left(r, Dw, al); continue
            sp = split(e, r)                                               # r = cut bond b
            if even and r == hi:                                           # even rank: its block now, centre G Lambda at b-1
                e.plan[r-1] = sp['plan_bm1']; e.bond[r].dims[:] = sp['dims']
                snap = self._snap(r-1, sp['centre_bm1'], None, None)
                snap['plan'][r-1] = sp['plan_bm1']; snap['RH'][r], snap['GR'][r] = sp['R']; snap['dims'][r] = sp['dims'].copy()
            if (not even) and r == lo:                                     # odd rank: its block now, centre Lambda B at b
                e.plan[r] = sp['plan_b']
                snap = self._snap(r, sp['centre_b'], sp['L'], sp['R'])
                snap['plan'][r] = sp['plan_b']; snap['dims'][r] = sp['dims'].copy(); self.V = inverse(sp['lam'])
            if even and r == lo and snap is not None:                      # even rank >= 2: rotate its first layer into this split's basis
                pa = snap['plan'][lo]; dims = snap['dims'][lo+1]; bl = ed.Bond.__new__(ed.Bond); bl.__dict__ = dict(e.bond[lo].__dict__); bl.dims = sp['dims'].copy()
                br = ed.Bond.__new__(ed.Bond); br.__dict__ = dict(e.bond[lo+1].__dict__); br.dims = dims.copy()
                pn = ed.Plan(e.model, lo, bl, br); Mn = cp.zeros(pn.size); Mo = snap['M'][lo]
                for i, o, m, c in _labels(pa, 'M'):
                    k = int(pn.DL[i])
                    if k:
                        Mn[int(pn.Moff[i]):int(pn.Moff[i])+k*c] = (cp.asarray(sp['vh'][i]) @ Mo[o:o+m*c].reshape(m, c)).ravel()
                snap['M'][lo] = Mn; snap['plan'][lo] = pn; snap['dims'][lo] = sp['dims'].copy()
                snap['LH'][lo], snap['GL'][lo] = sp['L']; snap['RH'][lo], snap['GR'][lo] = sp['R']; self.V = inverse(sp['lam'])
            # serial continuation = move_left(b) without expansion: B_b right-orthonormal, centre G Lambda at b-1
            e.plan[r] = sp['plan_b']; e.plan[r-1] = sp['plan_bm1']; e.M[r] = sp['B']; e.M[r-1] = sp['centre_bm1']
        assert snap is not None
        # install this rank's block, drop every other layer and environment
        for r in range(n):
            e.M[r] = None
        for r in range(n+1):
            e.LH[r] = e.GL[r] = e.Q[r] = e.RH[r] = e.GR[r] = e.P[r] = None
        for r, a in snap['M'].items():
            e.M[r] = a
        for r, pl in snap['plan'].items():
            e.plan[r] = pl
        for r, d in snap['dims'].items():
            e.bond[r].dims[:] = d
        for r in snap['LH']:
            e.LH[r] = snap['LH'][r]; e.GL[r] = e.Q[r] = snap['GL'][r]
        for r in snap['RH']:
            e.RH[r] = snap['RH'][r]; e.GR[r] = e.P[r] = snap['GR'][r]
        if self.lo == 0:
            e.LH[0] = cp.zeros(1); e.GL[0] = e.Q[0] = cp.zeros(1)
        if self.hi == n:
            e.RH[n] = cp.zeros(1); e.GR[n] = e.P[n] = cp.zeros(1)
        for r in range(self.lo, self.hi):                                  # plans of the block must match its bonds
            assert e.plan[r].size == e.M[r].size, (r, e.plan[r].size, e.M[r].size)
        e._dev = None; cp.get_default_memory_pool().free_all_blocks(); e.noise = 0.0
        h = hashlib.sha1(); h.update(np.asarray([float(s['E']) for s in e.solves_rec]).tobytes()); self.digest = h.hexdigest()
        return E

    # ---- half sweeps of the block
    def sweep_left(self, Dw, al, tl):
        e = self.eng
        for r in range(self.hi-1, self.lo, -1):
            e.solve(r, tl); e.move_left(r, Dw, al)

    def sweep_right(self, Dw, al, tl):
        e = self.eng
        for r in range(self.lo, self.hi-1):
            e.solve(r, tl); e.move_right(r, Dw, al)
        if self.hi < self.n and (self.lr_solve or not self.cut_sweep):
            e.solve(self.hi-1, tl)

    # ---- boundary step, left member (sends its solved last layer, receives the split)
    def step_left(self, sweep, phase):
        e = self.eng; b = self.hi; L = self.right; rec = dict(sweep=sweep, phase=phase, b=b, role='L', t_start=time.time()-e.t_origin)
        if e._dev is not None:
            r, H, x = e._dev; e._dev = None; del H; assert r == b-1
        else:
            x = e.M[b-1]/cp.linalg.norm(e.M[b-1])
        t = time.time(); L.barrier(); rec['wait'] = time.time()-t
        t = time.time(); nb = 0
        for a in (x, np.asarray(e.bond[b-1].dims, dtype=np.int32), e.LH[b-1], e.GL[b-1]):
            L.send(a); nb += int(a.nbytes)
        rec['send'] = time.time()-t; rec['bytes_sent'] = nb
        t = time.time(); dims = cp.asnumpy(L.recv()).astype(e.bond[b].dims.dtype); rec['idle'] = time.time()-t   # = Rr's compute + first message
        t = time.time(); C = L.recv(); RH = L.recv(); GR = L.recv(); info = cp.asnumpy(L.recv()); rec['recv'] = time.time()-t
        rec['bytes_recv'] = int(C.nbytes+RH.nbytes+GR.nbytes)
        e.bond[b].dims[:] = dims; e.plan[b-1] = ed.Plan(e.model, b-1, e.bond[b-1], e.bond[b]); assert e.plan[b-1].size == C.size
        e.M[b-1] = C; e.RH[b] = RH; e.GR[b] = e.P[b] = GR
        rec.update(E=float(info[0]), fidelity=float(info[1]), t_end=time.time()-e.t_origin); self.steps.append(rec)
        self.log(f'cut {b} (left): E = {rec["E"]:.10f}, waited {rec["wait"]:.2f} + {rec["idle"]:.2f} s, transfer {rec["send"]+rec["recv"]:.3f} s')

    # ---- boundary step, right member (merge, solve, split)
    def step_right(self, sweep, phase, Dw, al, tl):
        e = self.eng; b = self.lo; L = self.left; rec = dict(sweep=sweep, phase=phase, b=b, role='R', t_start=time.time()-e.t_origin)
        assert e._dev is None or e._dev[0] != b
        e._dev = None
        t = time.time(); L.barrier(); rec['wait'] = time.time()-t
        t = time.time(); C = L.recv(); dims = cp.asnumpy(L.recv()).astype(e.bond[b-1].dims.dtype); LH = L.recv(); GL = L.recv(); rec['recv'] = time.time()-t
        rec['bytes_recv'] = int(C.nbytes+LH.nbytes+GL.nbytes)
        t = time.time(); merge(e, b, C, dims, LH, GL, self.V, Dw, al); del C, LH, GL
        guess = e.M[b].copy(); cp.cuda.Device().synchronize(); rec['merge'] = time.time()-t
        t = time.time(); e.tag = 'cut'; E = e.solve(b, tl)
        if self.cut_sweep:
            guess = None; e.move_left(b, Dw, al); e.solve(b-1, tl); e.move_right(b-1, Dw, al); E = e.solve(b, tl)
        e.tag = ''; rec['solve'] = time.time()-t
        fid = float(abs(cp.dot(guess, e.M[b]))) if guess is not None and guess.size == e.M[b].size else float('nan'); del guess
        t = time.time(); sp = split(e, b); rec['split'] = time.time()-t
        self.V = inverse(sp['lam'])
        e.bond[b].dims[:] = sp['dims']; e.plan[b] = sp['plan_b']; e.M[b] = sp['centre_b']    # own: centre Lambda B_b, L[b] from G, R[b]
        e.LH[b], e.GL[b] = sp['L']; e.Q[b] = e.GL[b]; e.RH[b], e.GR[b] = sp['R']; e.P[b] = e.GR[b]
        t = time.time(); nb = 0
        for a in (np.asarray(sp['dims'], dtype=np.int32), sp['centre_bm1'], sp['R'][0], sp['R'][1], np.asarray([E, fid])):
            L.send(a); nb += int(a.nbytes)
        rec['send'] = time.time()-t; rec['bytes_sent'] = nb
        e.M[b-1] = None; e.LH[b-1] = e.GL[b-1] = e.Q[b-1] = None; del sp
        cp.get_default_memory_pool().free_all_blocks()
        rec.update(E=float(E), fidelity=fid, t_end=time.time()-e.t_origin); self.steps.append(rec)
        self.log(f'cut {b} (right): E = {E:.10f}, 1 - fidelity {1-fid:.2e}, merge {rec["merge"]:.2f} solve {rec["solve"]:.2f} split {rec["split"]:.2f} s, '
                 f'waited {rec["wait"]:.2f} s, transfer {rec["send"]+rec["recv"]:.3f} s')

    # ---- one parallel sweep per schedule entry
    def run(self, entries, first_sweep=2, after=None):
        e = self.eng; even = self.rank % 2 == 0; k = self.rank; p = self.p
        for sw, (Dw, al, tl, nz) in enumerate(entries, start=first_sweep):
            e.noise = nz; e.sweep_no += 1; e.sweep_D = Dw; e.stats['truncation'] = 0.0; ts = time.time()
            e.tag = 'A'
            (self.sweep_left if even else self.sweep_right)(Dw, al, tl); ta = time.time()
            if (not even) and k+1 <= p-1:
                self.step_left(sw, 'A')
            if even and k >= 2:
                self.step_right(sw, 'A', Dw, al, tl)
            tb = time.time(); e.tag = 'B'
            (self.sweep_right if even else self.sweep_left)(Dw, al, tl); tc = time.time()
            if even and k+1 <= p-1:
                self.step_left(sw, 'B')
            if not even:
                self.step_right(sw, 'B', Dw, al, tl)
            td = time.time(); e.noise = 0.0
            self.phases.append(dict(sweep=sw, D=Dw, alpha=al, A=ta-ts, stepA=tb-ta, B=tc-tb, stepB=td-tc, t_end=td-e.t_origin,
                                    largest_bond=int(max(int(e.bond[r].dims.sum()) for r in range(self.lo, self.hi+1))),
                                    pool_gib=float(getattr(e, 'peak', 0))/2**30, discarded=float(e.stats['truncation'])))
            self.log(f'sweep {sw} D={Dw} exp={al:.0e}: phase A {ta-ts:.2f} s, step {tb-ta:.2f} s, phase B {tc-tb:.2f} s, step {td-tc:.2f} s')
            if after:
                after(self)


def default_bounds(model, D, p):
    """Cut bonds for p ranks: only bonds b whose layer b is not larger than layer b-1 (layer b is solved on the critical
    path of the boundary step), placed to balance an estimate of the work per layer, d_r D_left D_right (D_left, D_right
    = min(D, product of the layer dimensions on that side))."""
    d = [model.kinds[s].S for s in model.site_kind]; n = len(d); lg = np.log(np.asarray(d, dtype=float))
    Dl = [min(D, float(np.exp(lg[:r].sum()))) for r in range(n)]; Dr = [min(D, float(np.exp(lg[r+1:].sum()))) for r in range(n)]
    w = np.array([d[r]*Dl[r]*Dr[r] for r in range(n)]); cum = np.concatenate([[0.0], np.cumsum(w)]); bounds = [0]
    for k in range(1, p):
        cands = [b for b in range(bounds[-1]+2, n-2*(p-k)+1) if d[b] <= d[b-1]]
        bounds.append(min(cands, key=lambda b: abs(cum[b]-k*cum[-1]/p)))
    return bounds + [n]
