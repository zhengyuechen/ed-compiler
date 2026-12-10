#!/usr/bin/env python3
"""Kohn Drude weight D_0 = d^2 E_0 / dA_x^2 at A = 0 of the single-band Hubbard model (edc.hubbard.sym.hubbard_model) on a
square Cluster, in real arithmetic.

Peierls phases: every term that moves charge q from a to b along one image of a bond (lattice displacement dx_ab) gets
exp(i q A dx_ab):  H(A) = sum_img [h O_ab exp(i q A dx_ab) + h.c.], with q = 1 for the hopping (h = -(t + t_n occupation))
and q = 2 for the pair part of t_c (h = +t_c, both electrons move the same way); the spin-flip part of t_c moves no charge.
Then
    tau_xx  = d^2 H / dA^2 |_0 = -sum_img q^2 dx^2 h (O_ab + h.c.)                (real symmetric)
    K_x     = -i dH/dA |_0    = sum_img q dx h (O_ab - O_ab^+)                       (real antisymmetric)
    D_0     = <tau_xx> - Lambda,  Lambda = 2 <phi| (H - E_0)^-1 |phi>,  phi = K_x |psi_0>
(second-order perturbation theory; -J (H - E_0)^-1 J = K^T (H - E_0)^-1 K).  D_0 is the total (extensive) curvature.
It is the ground-state Drude weight only when psi_0 is the ground state of the whole system: Kohn works in one sector and
does not scan the others.  If the current sector has a level below E_0 (psi_0 is not the ground state), D_0 is the
curvature of that excited level and Lambda converges slowly and not monotonically; drude() returns ritz_min - E_0 and
warns when it is negative (with E_0 below the whole current spectrum Lambda rises monotonically with the step).

Images: on a small torus several images of a bond join the same pair of sites (vector_bonds adds their values).  The
current and tau tables are summed over the images with their own dx (sum h dx and sum h dx^2 per pair, dx taken from a to
b with a < b), never from one shortest displacement: on sqrt8 the two diagonal images of a pair have dx = +1 and -1 and
their current cancels; the four third-neighbour images (t'', t''_n) of a pair have dx = +2, 0, -2, 0: no current,
tau 8 t''.

Sectors: K_x commutes with translations and the spin flip, changes sign under C2 and Mx and keeps it under My; C4 and the
diagonal mirrors map it to K_y.  The ground state is taken in the sector (k, irrep, flip) restricted to the point
operations {E, C2, Mx, My} (irreps of the full little group that agree there merge into one sector); phi lies in the
sector with the same k and flip and characters chi(g) s(g), s = +1 (E, My), -1 (C2, Mx).  Both sectors must be real.

The product K_x (ground-state sector -> phi sector) and tau_xx are generated C (CPU) or CUDA (GPU) kernels appended to the
ground-state engine's source and compiled as a library of their own (its global tables are bound to the ground-state
engine's tables before every call, so the engines' own libraries are never rebound).  Lambda: Lanczos in the phi sector
started from phi / |phi|, [(T_m - E_0)^-1]_00 as a continued fraction, step by step."""
import math, ctypes, re, time, warnings
import numpy as np
import edc
import edc.lattice.square as el
from edc.hubbard import sym as hs

XOPS = ('E', 'C2', 'Mx', 'My')
XSIGN = {'E': 1, 'C2': -1, 'Mx': -1, 'My': 1}
_ORDER = ['PT', 'MSK', 'CHR', 'CHI_', 'JAU', 'JAD', 'JB', 'REPU', 'G0', 'UREP', 'SP', 'SI', 'DSTR', 'BITS', 'RANK', 'STU',
          'STD', 'SGA', 'APPR', 'SIS', 'CPL', 'HA', 'HAI']        # the order of bind() in edc.hubbard.sym.source


def x_moments(cl, vecs, value=1.0):
    """{(a, b): (sum_img value, sum_img value dx, sum_img value dx^2)} over the images r -> r + v (v in vecs) of each pair
    a < b, dx the x component of the image's displacement from a to b.  The first entry equals vector_bonds(cl, vecs,
    value)[(a, b)] (same additions in the same order)."""
    out = {}
    for s in range(cl.N):
        x, y = cl.coord[s]
        for dx, dy in vecs:
            o = cl.site(x+dx, y+dy)
            if o == s:
                raise ValueError(f'x_moments: ({dx}, {dy}) maps a site to itself on this cluster')
            key = (min(s, o), max(s, o)); d = dx if s == key[0] else -dx
            m0, m1, m2 = out.get(key, (0.0, 0.0, 0.0))
            out[key] = (m0+float(value), m1+float(value)*d, m2+float(value)*d*d)
    return out


def _kernel_source(eng, target):
    """krow / kmv: rows of K_x (anti = 1) or tau_xx (anti = 0) for the states SU_[i], SD_[i] of any sector of the same
    group, pulling from x in eng's sector (eng's tables).  Hopping slots as eng's HA (A), t_c pair slots fi * NS + a (P);
    the spin-flip part of t_c is left out (it carries no current)."""
    L, tab = eng.L, eng.tab
    tn = eng.has_tn
    body = []
    for fi, f in enumerate(eng._fams):
        groups = {}
        for a, (b, _) in f.items():
            assert b > a, (a, b)                               # shifts >> (b - a) and the sign of `anti` assume a < b
            groups[b-a] = groups.get(b-a, 0) | (1 << a)
        for sp in ('u', 'd'):
            ix = (f'({fi}*NS + a)*3 + POPC({"d" if sp == "u" else "u"} & FL{fi}[a])' if tn else f'{fi}*NS + a')
            ex = ' | '.join(f'(({sp} ^ ({sp} >> {dd})) & {hs._hex(m)})' for dd, m in sorted(groups.items()))
            tgt = f'{sp} ^ FL{fi}[a]'
            if tab:
                rk = f'(ranku({tgt}), idd' if sp == 'u' else f'(iuu, rankd({tgt})'
                find = (f'int rq, st; long long rb; vt ph; rep_t{rk}, &rq, &rb, &st, &ph); '
                        f'u64 f = (u64)rq * (u64)DD + (u64)rb; u64 w = BITS[f >> 6]; ')
            else:
                arg = f'({tgt}, d' if sp == 'u' else f'(u, {tgt}'
                find = (f'st_t ru, rd; int st; vt ph; rep_of{arg}, &ru, &rd, &st, &ph); '
                        f'u64 f = (u64)REPU[ranku(ru)] * (u64)DD + (u64)rankd(rd); u64 w = BITS[f >> 6]; ')
            # anti: +1 when the row state holds the electron on b (it came a -> b), -1 when on a
            body.append(f'{{ st_t z = {ex}; while (z) {{ int a = FFS(z) - 1; z &= z - 1; '
                        f'double h = A[{ix}] * ((POPC({sp} & BT{fi}[a]) & 1) ? -1.0 : 1.0); if (anti && (({sp} >> a) & 1u)) h = -h; '
                        + find + 'if (!((w >> (f & 63)) & 1ull)) continue; '
                        'i64 j = (i64)RANK[f >> 6] + POPC64(w & ((1ull << (f & 63)) - 1)); '
                        'acc += (h * SQVAL(st)) * ph * x[j]; } }')
    for fi, f in enumerate(eng._tcf):
        groups = {}
        for a, (b, _) in f.items():
            assert b > a, (a, b)
            groups[b-a] = groups.get(b-a, 0) | (1 << a)
        exs = ['(' + ' | '.join(f'(({sp} ^ ({sp} >> {dd})) & {hs._hex(m)})' for dd, m in sorted(groups.items())) + ')' for sp in ('u', 'd')]
        if tab:
            find = (f'int rq, st; long long rb; vt ph; rep_t(ranku(u ^ FLC{fi}[a]), rankd(d ^ FLC{fi}[a]), &rq, &rb, &st, &ph); '
                    'u64 f = (u64)rq * (u64)DD + (u64)rb; u64 w = BITS[f >> 6]; ')
        else:
            find = (f'st_t ru, rd; int st; vt ph; rep_of(u ^ FLC{fi}[a], d ^ FLC{fi}[a], &ru, &rd, &st, &ph); '
                    'u64 f = (u64)REPU[ranku(ru)] * (u64)DD + (u64)rankd(rd); u64 w = BITS[f >> 6]; ')
        # pair part: up and down on the same site of the bond (u_a = d_a); the spin flip (u_a != d_a) is skipped
        body.append(f'{{ st_t z = {exs[0]} & {exs[1]} & ~(u ^ d); while (z) {{ int a = FFS(z) - 1; z &= z - 1; '
                    f'double h = P[{fi}*NS + a] * (((POPC(u & BTC{fi}[a]) + POPC(d & BTC{fi}[a])) & 1) ? -1.0 : 1.0); '
                    'if (anti && ((u >> a) & 1u)) h = -h; '
                    + find + 'if (!((w >> (f & 63)) & 1ull)) continue; '
                    'i64 j = (i64)RANK[f >> 6] + POPC64(w & ((1ull << (f & 63)) - 1)); '
                    'acc += (h * SQVAL(st)) * ph * x[j]; } }')
    o = ['// ---- Kohn: K_x and tau_xx (edc.hubbard.kohn)',
         'DEV vt krow(i64 i, const vt* x, int anti, const double* A, const double* P, const st_t* SU_, const st_t* SD_) {'
         ' st_t u = SU_[i], d = SD_[i]; vt acc = 0.0;' + (' long long iuu = ranku(u), idd = rankd(d);' if tab else '')]
    o += ['  '+b for b in body]
    own = ('int rq, st; long long rb; vt ph; rep_t(iuu, idd, &rq, &rb, &st, &ph);' if tab
           else 'st_t ru, rd; int st; vt ph; rep_of(u, d, &ru, &rd, &st, &ph);')
    o.append(f'  {own} return acc * ISQVAL(st); }}')       # |Stab| of the row state: a count, the same in every sector
    if target == 'cuda':
        o.append('extern "C" __global__ void kmv(const vt* __restrict__ x, vt* __restrict__ y, i64 n, int anti, const double* A,'
                 ' const double* P, const st_t* SU_, const st_t* SD_) {'
                 ' i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; y[i] = krow(i, x, anti, A, P, SU_, SD_); }')
    else:
        o.append('void kmv(const vt* x, vt* y, i64 n, int anti, const double* A, const double* P, const st_t* SU_, const st_t* SD_) {\n'
                 '#pragma omp parallel for schedule(dynamic, 1024)\n'
                 ' for (i64 i = 0; i < n; i++) y[i] = krow(i, x, anti, A, P, SU_, SD_); }')
    return '\n'.join(o)+'\n'


def _sector_ops(cl, k, irrep):
    return [o for o in cl.little_group(k) if o in el.IRREPS[irrep] and o in XOPS]


def current_irrep(cl, k, irrep):
    """Name of the irrep (edc.lattice.square.IRREPS) of K_x |psi> for psi in (k, irrep) restricted to {E, C2, Mx, My}."""
    ops = _sector_ops(cl, k, irrep)
    want = {o: el.IRREPS[irrep][o]*XSIGN[o] for o in ops}
    if any(abs(complex(v).imag) > 0 or abs(abs(v)-1) > 1e-12 for v in want.values()):
        raise ValueError(f'Kohn: irrep {irrep} has complex characters on {ops}')
    for name in ('A1', 'A2', 'B1', 'B2', 'Bx', 'By', 'E+', 'E-'):
        if _sector_ops(cl, k, name) == ops and all(el.IRREPS[name][o] == want[o] for o in ops):
            return name
    raise ValueError(f'Kohn: no irrep with characters {want} on {ops}')


class Kohn:
    """Ground state, K_x, tau_xx and D_0 for hubbard_model(cl, t, tp, tn, tnp, U, V, Vud, tc, tpp, tnpp) in the sector (k, irrep,
    flip) restricted to {E, C2, Mx, My}.  engine_kw go to both HubbardSym engines (device, stored, tab, ...)."""

    def __init__(self, cl, nup, ndn, k=(0.0, 0.0), irrep='A1', flip=0, t=1.0, tp=0.0, tn=0.0, tnp=0.0, U=0.0, V=0.0, Vud=0.0,
                 tc=0.0, allow_su2_breaking=False, device='cpu', tpp=0.0, tnpp=0.0, **engine_kw):
        if not isinstance(cl, el.Cluster):
            raise ValueError('Kohn: an edc.lattice.square.Cluster')
        t0 = time.perf_counter()
        self.cl, self.device = cl, device
        self.params = dict(t=t, tp=tp, tn=tn, tnp=tnp, U=U, V=V, Vud=Vud, tc=tc, allow_su2_breaking=allow_su2_breaking, tpp=tpp,
                           tnpp=tnpp)
        kw = hs.hubbard_model(cl, t=t, tp=tp, tn=tn, tnp=tnp, U=U, V=V, Vud=Vud, tc=tc, allow_su2_breaking=allow_su2_breaking,
                              tpp=tpp, tnpp=tnpp)
        self.irrep_src, self.irrep_dst = irrep, current_irrep(cl, k, irrep)
        self.ops = _sector_ops(cl, k, irrep)
        self.src = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=irrep, flip=flip, device=device, point_ops=list(XOPS), **kw, **engine_kw)
        self.dst = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=self.irrep_dst, flip=flip, device=device, point_ops=list(XOPS),
                                 **kw, **engine_kw)
        if not (self.src.real and self.dst.real):
            raise ValueError(f'Kohn: sector k={k} is not real')
        self._tables(kw, t, tp, tn, tnp, tc, tpp, tnpp)
        self.src_text = self.src.src + _kernel_source(self.src, 'cuda' if device == 'gpu' else 'c')
        if device == 'gpu':
            import cupy as cp
            self.mod = cp.RawModule(code=self.src_text, options=('-std=c++17',))
            self.kern = self.mod.get_function('kmv')
            self.dev = {nm: cp.asarray(a) for nm, a in self.tabs.items()}
        else:
            # the table order of the generated bind() has to be _ORDER (a copy of HubbardSym._bind_cpu's)
            line = next(ln for ln in self.src.src.splitlines() if ln.startswith('void bind('))
            got = [nm for nm, _ in sorted(((m.group(1), int(m.group(2))) for m in re.finditer(r'(\w+) = \(const [^)]*\)p\[(\d+)\]', line)),
                                          key=lambda a: a[1])]
            assert got == _ORDER, f'Kohn: bind() of edc.hubbard.sym has the tables {got}, expected {_ORDER}'
            self.lib, self.compile_seconds, _ = edc.compile_source(self.src_text, 'hubkohn')
        self.setup_seconds = time.perf_counter()-t0

    # -------------------------------------------------- tables
    def _tables(self, kw, t, tp, tn, tnp, tc, tpp=0.0, tnpp=0.0):
        cl, L, eng = self.cl, self.cl.N, self.src
        nn, dg, th = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))
        hops = [x_moments(cl, nn, t)] + ([x_moments(cl, dg, tp)] if tp else []) + ([x_moments(cl, th, tpp)] if tpp else [])
        tns = (([x_moments(cl, nn, tn)] if tn else []) + ([x_moments(cl, dg, tnp)] if tnp else [])
               + ([x_moments(cl, th, tnpp)] if tnpp else []))
        tcs = [x_moments(cl, nn, tc)] if tc else []
        S = lambda ms, pr, i: sum(m.get(pr, (0.0, 0.0, 0.0))[i] for m in ms)
        # the images reproduce the engine's couplings pair by pair
        for ms, kind in ((hops, 'hops'), (tns, 'tns'), (tcs, 'tcs')):
            prs = set().union(*[set(m) for m in ms]) | {pr for d in eng.model[kind].values() for pr in d}
            for pr in prs:
                ref = sum(d.get(pr, 0.0) for d in eng.model[kind].values())
                assert abs(S(ms, pr, 0)-ref) <= 1e-12*max(1.0, abs(ref)), (kind, pr, S(ms, pr, 0), ref)
        w = 3 if eng.has_tn else 1
        n = max(len(eng._fams)*L*w, 1); nc = max(len(eng._tcf)*L, 1)
        KA, TA, KP, TP = np.zeros(n), np.zeros(n), np.zeros(nc), np.zeros(nc)
        for fi, f in enumerate(eng._fams):
            for a, (b, _) in f.items():
                pr = (min(a, b), max(a, b)); s = (fi*L+a)*w
                for oc in range(w):
                    KA[s+oc] = -(S(hops, pr, 1)+oc*S(tns, pr, 1))       # q dx h, h = -(t + oc t_n), q = 1
                    TA[s+oc] = S(hops, pr, 2)+oc*S(tns, pr, 2)          # -q^2 dx^2 h
        for fi, f in enumerate(eng._tcf):
            for a, (b, _) in f.items():
                pr = (min(a, b), max(a, b))
                KP[fi*L+a] = 2.0*S(tcs, pr, 1)                          # q = 2, h = +t_c
                TP[fi*L+a] = -4.0*S(tcs, pr, 2)
        self.tabs = dict(KA=KA, TA=TA, KP=KP, TP=TP)

    # -------------------------------------------------- products
    def _bind(self):
        """Point this library's tables at the ground-state engine's (before every call: libraries with the same text are
        shared)."""
        e = self.src
        if self.device == 'gpu':
            for nm, a in e.dev.items():
                self.mod.get_global(nm).copy_from_host(np.array([a.data.ptr], np.uint64).ctypes.data, 8)
            self.mod.get_global('DD').copy_from_host(np.array([e.dd], np.int64).ctypes.data, 8)
            return
        arrs = {k: np.ascontiguousarray(v) for k, v in e.arrs.items()}
        self._ptrs = (ctypes.c_void_p*len(_ORDER))(*[arrs[k].ctypes.data for k in _ORDER])
        self._keep = arrs
        self.lib.bind(self._ptrs, ctypes.c_longlong(e.dd))

    def _kmv(self, x, y, anti, rows):
        self._bind()
        A, P = ('KA', 'KP') if anti else ('TA', 'TP')
        n = rows.dim
        if self.device == 'gpu':
            block = 256
            self.kern(((max(n, 1)+block-1)//block,), (block,), (x, y, np.int64(n), np.int32(anti), self.dev[A], self.dev[P],
                                                                 rows.dev['STU'], rows.dev['STD']))
            return y
        Pp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        self.lib.kmv(Pp(x), Pp(y), ctypes.c_int64(n), ctypes.c_int(anti), Pp(self.tabs[A]), Pp(self.tabs[P]),
                     Pp(rows.arrs['STU']), Pp(rows.arrs['STD']))
        return y

    def apply_current_x(self, psi, out=None):
        """phi = K_x psi: psi in the ground-state sector (self.src), phi in the current sector (self.dst)."""
        xp = self.src.xp
        out = xp.empty(self.dst.dim, np.float64) if out is None else out
        return self._kmv(psi, out, 1, self.dst)

    def apply_tau_xx(self, psi, out=None):
        xp = self.src.xp
        out = xp.empty(self.src.dim, np.float64) if out is None else out
        return self._kmv(psi, out, 0, self.src)

    def tau_xx(self, psi):
        """<psi|tau_xx|psi> / <psi|psi>."""
        _, dot = hs._vec_ops(self.src.xp, True)
        y = self.apply_tau_xx(psi)
        return dot(psi, y)/dot(psi, psi)

    # -------------------------------------------------- ground state and Lambda
    def ground_state(self, tol=1e-14, rtol=1e-11, maxit=3000):
        """Lowest state of the ground-state sector: (psi normalised, E_0 = <psi|H|psi>, |H psi - E_0 psi|)."""
        hs.lanczos(self.src, tol=tol, maxit=maxit, rtol=rtol)
        return hs.ground_state_vector(self.src)

    def lambda_cf(self, phi, E0, steps=400, tol=1e-14, stable=3, fixed=False, breakdown=1e-12):
        """Lambda = 2 <phi|(H - E0)^-1|phi> in the current sector: Lanczos from phi / |phi| (two vectors), the continued
        fraction of [(T_m - E0)^-1]_00 after every step.  Stops after `steps`, when the Krylov space is exhausted
        (beta < breakdown max(1, |alpha|)), or (unless fixed) when Lambda changes by less than tol |Lambda| for `stable`
        steps.  Returns dict(Lambda, history (Lambda after each step), A, B, steps, exhausted, converged, ritz_min (lowest
        eigenvalue of T_m))."""
        from scipy.linalg import eigvalsh_tridiagonal
        eng = self.dst; xp = eng.xp; n = eng.dim
        axpy, dot = hs._vec_ops(xp, True)
        scale2 = None
        if xp is np and hasattr(eng.lib, 'vdot_re'):             # threaded loops from the engine's generated library
            lib = eng.lib; Pp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
            lib.vdot_re.restype = ctypes.c_double
            dot = lambda a, b: lib.vdot_re(Pp(a), Pp(b), ctypes.c_int64(n))
            axpy = lambda c, x, y: lib.axpy(ctypes.c_double(c), Pp(x), Pp(y), ctypes.c_int64(n))
            scale2 = lambda a, ca, b, cb: lib.scale2(Pp(a), ctypes.c_double(ca), Pp(b), ctypes.c_double(cb), ctypes.c_int64(n))
        nrm2 = dot(phi, phi)
        out = dict(phi2=nrm2, A=[], B=[], history=[], steps=0, exhausted=False, converged=False)
        if n == 0 or nrm2 == 0.0:
            out.update(Lambda=0.0, ritz_min=None, exhausted=True)
            return out
        v = xp.array(phi, dtype=np.float64, copy=True); v *= 1.0/math.sqrt(nrm2)
        u = xp.zeros(n, np.float64)
        A, B, hist = out['A'], out['B'], out['history']; hits = 0
        for it in range(1, steps+1):
            eng.matvec(v, u, accumulate=True)
            al = dot(v, u); axpy(-al, v, u)
            be = math.sqrt(max(dot(u, u), 0.0))
            A.append(al)
            g = 0.0                                               # [(T_m - E0)^-1]_00, inner fraction first
            for j in range(len(A)-1, -1, -1):
                g = 1.0/(A[j]-E0-(B[j]**2*g if j < len(B) else 0.0))
            lam = 2.0*nrm2*g; hist.append(lam); out['steps'] = it
            if be < breakdown*max(1.0, abs(al)):
                out['exhausted'] = True; break
            if len(hist) > 1 and abs(hist[-1]-hist[-2]) <= tol*abs(lam):
                hits += 1
                if hits >= stable and not fixed:
                    out['converged'] = True; break
            else:
                hits = 0
            B.append(be)
            if scale2 is not None:
                scale2(u, 1.0/be, v, -be)
            else:
                u *= 1.0/be; v *= -be
            v, u = u, v
        m = len(A)
        out['ritz_min'] = float(eigvalsh_tridiagonal(np.array(A), np.array(B[:m-1]), select='i', select_range=(0, 0))[0]) if m > 1 else A[0]
        out['Lambda'] = hist[-1]
        return out

    def drude(self, psi=None, E0=None, **cf):
        """D_0 = <tau_xx> - Lambda for the ground state of the sector (or psi with energy E0, both given).  Returns
        dict(D0, tau, Lambda, phi2 = <psi|K^T K|psi> = <J_x^2>, E0, residual, cf (lambda_cf), below = lowest Ritz value of
        the current sector minus E0 (negative: a level below E0 there, psi is not the ground state; a warning is issued),
        dims, seconds).  D_0 is the ground-state Drude weight only if psi is the ground state of the whole system."""
        t0 = time.perf_counter()
        res = None
        if psi is None:
            psi, E0, res = self.ground_state()
        _, dot = hs._vec_ops(self.src.xp, True)
        nrm = math.sqrt(dot(psi, psi))
        psi = psi*(1.0/nrm)
        tau = self.tau_xx(psi)
        phi = self.apply_current_x(psi)
        c = self.lambda_cf(phi, E0, **cf)
        below = None if c['ritz_min'] is None else c['ritz_min']-E0
        if below is not None and below < -1e-10*max(1.0, abs(E0)):
            warnings.warn(f'Kohn: the current sector ({self.irrep_dst}) has a level {below:.3e} below E0: psi is not the ground '
                          'state, D0 is the curvature of an excited level', RuntimeWarning, stacklevel=2)
        return dict(D0=tau-c['Lambda'], below=below, tau=tau, Lambda=c['Lambda'], phi2=c['phi2'], E0=E0, residual=res, cf=c,
                    dims=(self.src.dim, self.dst.dim), irreps=(self.irrep_src, self.irrep_dst), seconds=time.perf_counter()-t0)
