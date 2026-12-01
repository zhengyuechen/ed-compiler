#!/usr/bin/env python3
"""[kq0.py of r2-q0-test1 (md5 42caa963) with two additions: EDC_PRECOMPILE_ALL=thread compiles every scan of the job at once
(edc_sub.precompile_many); EDC_PRECOMPILE=thread|process|serial calls
edc_sub.precompile on the block list before each block scan; the main loop is under a __main__ guard (process mode).]
q = 0 three-sublattice (E) static spin response of the lowest singlet of kagome tori, with ed-compiler (edc_sub.SubEngine).

    $PY kq0.py '{"tori": [["36d", "2,2,-2,4"], ...], "steps": 300, "device": "gpu", "sz1": true, "scan_tol": 1e-9}'

For every torus (periods A1 = (a, b), A2 = (c, d) in lattice coordinates, edc_lattices.LatticeCluster('kagome', A1, A2)):
 1. block scan: lowest level of every symmetry block (hs.sectors: momentum star x 1D irrep x spin flip) at S_z = 0, and at
    S_z = 1 when "sz1" is set.  Spin flip F = (-1)^(N/2 - S) on S_z = 0, so the blocks with F = (-1)^(N/2) hold even S and
    the others odd S:  E_s = lowest even-S level,  E_t = lowest odd-S level,  Delta_t = E_t - E_s.
 2. the lowest singlet |s> in the sector "S_z = 0, all translations with momentum k_s, no point group, no spin flip".
 3. three Lanczos runs started from O_1|s>, O_2|s>, (O_1 + O_2)|s>, with O_a = sum_j c^a_j S^z_j,
    c^1 = sqrt(3/2) (1, -1, 0), c^2 = sqrt(1/2) (1, 1, -2) on the three sublattices (sum_j (c^a_j)^2 = N for both).
    Moments m_k(a) = <s|O_a (H - E_s)^k O_a|s>, cross moment x_k = [m_k(1+2) - m_k(1) - m_k(2)] / 2.
    chi_ab = (2 / N) <s|O_a (H - E_s)^(-1) O_b|s>;  chi_E = (chi_11 + chi_22) / 2 = (2/N) <s|O_w^+ (H-E_s)^(-1) O_w|s> with
    O_w = sum_j exp(2 pi i s_j / 3) S^z_j.   Exact sum rule used as a check:  m_1(1) + m_1(2) = -2 E_s  on every torus.
Blocks of at most DENSE states are diagonalised in full (matrix built column by column with the engine's product)."""
import sys, os, json, math, cmath, time, traceback
CODE = os.environ.get('EDC_CODE', '${SCRATCH}/gapcert/local/probecross/code_v2')
sys.path[:0] = [CODE + '/bench', CODE]
import numpy as np
from scipy.linalg import eigh_tridiagonal
import edc, edc_lattices as L, edc_sub, edc_hubbard_sym as hs
import corr_tools as ct

TD = os.environ.get('TASK_DIR', '.')
ARGS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
DEV = ARGS.get('device', 'gpu'); STEPS = int(ARGS.get('steps', 300)); DENSE = int(ARGS.get('dense', 3000))
SCAN_TOL = float(ARGS.get('scan_tol', 1e-9)); FLOOR = 1e-10; KS = (1, 0, -1, -2, -3)
res = dict(args=ARGS, tori={}, code=CODE)
T00 = time.perf_counter()


def save():
    res['seconds'] = time.perf_counter()-T00
    with open(os.path.join(TD, 'result.json.tmp'), 'w') as f:
        json.dump(res, f)
    os.replace(os.path.join(TD, 'result.json.tmp'), os.path.join(TD, 'result.json'))


def log(s):
    print(s, flush=True)


if DEV == 'gpu':
    import cupy as cp
    def freemem():
        cp.get_default_memory_pool().free_all_blocks()
    def tonp(x):
        return cp.asnumpy(x)
else:
    def freemem():
        pass
    def tonp(x):
        return np.asarray(x)


class KSec:
    """The cluster with only its translations, at momentum k (characters exp(-i k.t), the convention of LatticeCluster.group)."""

    def __init__(self, cl, k, G):
        self._cl = cl
        tr = [(list(p), ij) for p, ij, nm in G if nm == 'E']
        assert tr[0][0] == list(range(cl.N))
        ch = [cmath.exp(-1j*(k[0]*i+k[1]*j)) for _, (i, j) in tr]
        self._perms = [p for p, _ in tr]
        self.is_real = all(abs(c.imag) < 1e-9 for c in ch)
        self._chars = [float(round(c.real)) for c in ch] if self.is_real else ch

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def group(self, k, irrep='X0', ops=None, allowed=None):
        return self._perms, self._chars, ['E']


PRE = os.environ.get('EDC_PRECOMPILE', '')


def block_scan(cl, H, nup, N, tol):
    out = []
    secs = hs.sectors(cl, nup, N-nup)
    if PRE:
        pc = edc_sub.precompile(H, nup, cl, secs, device=DEV, mode=PRE, stored='partial', reserve_vectors=4)
        res.setdefault('precompile', []).append(dict(pc, nup=nup, N=N)); log(f'  precompile {pc}')
    for bi, (k, ir, fl, pops, mult) in enumerate(secs):
        t0 = time.perf_counter()
        e = edc_sub.SubEngine(H, nup, cl, k, ir, fl, device=DEV, point_ops=pops, stored='partial', reserve_vectors=4)
        E, its = None, 0
        if e.dim > 0:
            if e.dim <= 400:
                r = e.ground_energy(tol=1e-10, maxit=2000)
            else:
                r = e.ground_energy(tol=tol, maxit=4000, rtol=max(1e-9, 10*tol))
            E = float(np.atleast_1d(r[0])[0]); its = int(r[1])
        out.append(dict(block=bi, k=[k[0]/math.pi, k[1]/math.pi], irrep=ir, flip=fl, mult=mult, dim=int(e.dim), E=E, real=bool(e.real),
                        its=its, seconds=round(time.perf_counter()-t0, 2)))
        del e; freemem()
    return out


def spectrum_moments(A, B, E0, total):
    m = len(A)
    th, U = eigh_tridiagonal(np.array(A), np.array(B[:m-1]))
    x, w = th-E0, U[0]**2
    keep = w > FLOOR
    x, w = x[keep], w[keep]
    mom = {str(k): float(total*np.sum(w*x**k)) for k in KS}
    o = np.argsort(x); x, w = x[o], w[o]
    poles = []
    for xi, wi in zip(x, w):
        if poles and abs(xi-poles[-1][0]) < 1e-6:
            poles[-1][1] += float(wi)
        else:
            poles.append([float(xi), float(wi)])
    mm1 = sum(total*s/xx for xx, s in poles)
    contrib = sorted(([xx, total*s, (total*s/xx)/mm1] for xx, s in poles), key=lambda r: -r[2])[:4]
    return mom, dict(lowest=float(x.min()), positive=bool(x.min() > 0), n_poles=len(poles), first=[[p[0], p[1]] for p in poles[:6]],
                     largest_contributions=contrib, steps=m)


def probe(cl, H, nup, N, k, G, tag):
    out = {}
    sec = KSec(cl, k, G)
    t0 = time.perf_counter()
    e = edc_sub.SubEngine(H, nup, sec, (float(k[0]), float(k[1])), 'X0', 0, device=DEV, stored='partial', reserve_vectors=6)
    xp = e.xp; real = bool(e.real)
    dt = np.float64 if real else np.complex128
    _, dot = hs._vec_ops(xp, real)
    out.update(dim=int(e.dim), real=real, translations=len(sec._perms), setup_seconds=round(time.perf_counter()-t0, 1))
    log(f'  [{tag}] probe sector: {e.dim} states, real {real}, set-up {time.perf_counter()-t0:.0f} s')
    sub = np.array([cl.where(i)[0] for i in range(N)])
    c1 = math.sqrt(1.5)*np.array([1.0, -1.0, 0.0])[sub]; c2 = math.sqrt(0.5)*np.array([1.0, 1.0, -2.0])[sub]
    assert abs(c1 @ c1-N) < 1e-9 and abs(c2 @ c2-N) < 1e-9 and abs(c1 @ c2) < 1e-9 and abs(c1.sum()) < 1e-9 and abs(c2.sum()) < 1e-9
    pats = {'1': c1, '2': c2, '1+2': c1+c2}

    def Hx(x):
        y = xp.zeros_like(x); e.matvec(x, y); return y

    def field_op(h):
        m = cl.heisenberg(1.0)
        for i in range(N):
            m.field(i, float(h[i]))
        ap = e.operator(m)
        def D(x):
            y = xp.zeros_like(x); ap(x, y); y -= Hx(x); return y
        return D

    mom, info = {}, {}
    if e.dim <= DENSE:                                       # full diagonalisation of the block
        n = int(e.dim)
        def dense(op):
            M = np.zeros((n, n), dt)
            for i in range(n):
                x = xp.zeros(n, dt); x[i] = 1.0
                M[:, i] = tonp(op(x))
            return M
        Hd = dense(Hx)
        out['hermiticity'] = float(np.max(np.abs(Hd-Hd.conj().T)))
        w, V = np.linalg.eigh((Hd+Hd.conj().T)/2)
        E0 = float(w[0]); psi = V[:, 0]
        out.update(E0=E0, residual=float(np.linalg.norm(Hd @ psi-E0*psi)), method='dense', level_degeneracy_in_sector=int(np.sum(w < E0+1e-8)),
                   next_levels_in_sector=[float(v-E0) for v in w[1:4]])
        for nm, c in pats.items():
            Dd = dense(field_op(c))
            v = Dd @ psi
            a = np.abs(V.conj().T @ v)**2; x = w-E0
            keep = (a > FLOOR*float(np.sum(a))) & (x > 1e-9)
            tot = float(np.vdot(v, v).real)
            mom[nm] = {str(kk): float(np.sum(a[keep]*x[keep]**kk)) for kk in KS}
            xs, as_ = x[keep], a[keep]; o = np.argsort(xs)
            mm1 = float(np.sum(as_/xs))
            big = sorted(([float(xx), float(aa), float(aa/xx/mm1)] for xx, aa in zip(xs, as_)), key=lambda r: -r[2])[:4]
            info[nm] = dict(total=tot, overlap_with_ground_state=float(abs(np.vdot(psi, v))), lowest=float(xs[o][0]), positive=True,
                            first=[[float(xs[i]), float(as_[i]/tot)] for i in o[:6]], largest_contributions=big, steps=n)
    else:
        def residual(x):
            hp = Hx(x)
            E = float(dot(x, hp).real); hp -= E*x
            return E, math.sqrt(float(dot(hp, hp).real))
        psi, E0, r0, attempt = None, None, float('inf'), 0
        t1 = time.perf_counter()
        while r0 >= 1e-7 and attempt < 8:
            attempt += 1
            _, it1, _ = e.ground_energy(tol=1e-12, maxit=4000, rtol=1e-9, v0=psi)
            new, E0, r0 = hs.ground_state_vector(e, refine=0)
            e._lanczos = {}
            del psi
            psi = new; del new
            E0, r0 = residual(psi)
            log(f'  [{tag}] pass {attempt}: {it1} steps, E0 = {E0:.10f}, residual {r0:.1e}, {time.perf_counter()-t1:.0f} s')
        out.update(E0=E0, residual=r0, passes=attempt, method='lanczos', seconds_ground_state=round(time.perf_counter()-t1, 1))
        assert r0 < 1e-6, f'ground state not converged (residual {r0:.1e})'
        for nm, c in pats.items():
            t2 = time.perf_counter()
            r = field_op(c)(psi)
            tot = float(dot(r, r).real); ov = float(abs(dot(psi, r)))
            r *= 1.0/math.sqrt(tot)
            hs.lanczos(e, tol=0.0, maxit=min(STEPS, e.dim), v0=r, small=0)
            A, B = [float(v) for v in e._lanczos['A']], [float(v) for v in e._lanczos['B']]; e._lanczos = {}
            del r
            mom[nm], info[nm] = spectrum_moments(A, B, E0, tot)
            m200 = spectrum_moments(A[:min(200, len(A))], B[:min(200, len(A))], E0, tot)[0]
            info[nm].update(total=tot, overlap_with_ground_state=ov, seconds=round(time.perf_counter()-t2, 1),
                            mm1_change_200_steps=abs(m200['-1']-mom[nm]['-1'])/mom[nm]['-1'])
            with open(os.path.join(TD, f'lanczos_{tag}_{nm}.json'), 'w') as f:
                json.dump(dict(tag=tag, pattern=nm, E0=E0, total=tot, alphas=A, betas=B), f)
            log(f"  [{tag}] pattern {nm}: total {tot:.8f}, m_-1 {mom[nm]['-1']:.8f}, lowest pole {info[nm]['lowest']:.6f}, {time.perf_counter()-t2:.0f} s")
        del psi
    del e; freemem()
    x = {str(kk): (mom['1+2'][str(kk)]-mom['1'][str(kk)]-mom['2'][str(kk)])/2 for kk in KS}
    chi = (2.0/N)*np.array([[mom['1']['-1'], x['-1']], [x['-1'], mom['2']['-1']]])
    ev = np.linalg.eigvalsh(chi)
    S = (2.0/N)*np.array([[mom['1']['0'], x['0']], [x['0'], mom['2']['0']]])
    E0 = out['E0']
    out.update(moments=mom, cross=x, info=info, chi=chi.tolist(), chi_E=float(np.trace(chi)/2), chi_max=float(ev[1]), chi_min=float(ev[0]),
               S=S.tolist(), S_E=float(np.trace(S)/2),
               sum_rule_m1=dict(lhs=mom['1']['1']+mom['2']['1'], rhs=-2*E0, relative_error=abs(mom['1']['1']+mom['2']['1']+2*E0)/abs(2*E0)),
               bound_sqrt_m1_over_mm1=math.sqrt((mom['1']['1']+mom['2']['1'])/(mom['1']['-1']+mom['2']['-1'])),
               bound_m0_over_mm1=(mom['1']['0']+mom['2']['0'])/(mom['1']['-1']+mom['2']['-1']),
               lowest_visible=min(info['1']['lowest'], info['2']['lowest']))
    return out


PRE_ALL = os.environ.get('EDC_PRECOMPILE_ALL', '')


def precompile_job():
    """EDC_PRECOMPILE_ALL=thread|serial: every block scan of the job (all tori, S_z = 0 and, with sz1, S_z = 1) compiled
    together before the first scan (edc_sub.precompile_many)."""
    scans = []
    for tag, cn in ARGS.get('tori', []):
        if 'k' in ARGS.get('force', {}).get(tag, {}):
            continue
        A_ = [int(v) for v in cn.split(',')]
        cl = L.LatticeCluster('kagome', (A_[0], A_[1]), (A_[2], A_[3])); N = cl.N; H = cl.heisenberg(1.0)
        for nup in ((N//2, N//2+1) if ARGS.get('sz1') else (N//2,)):
            scans.append(dict(model=H, nup=nup, cl=cl, sectors=hs.sectors(cl, nup, N-nup), stored='partial', reserve_vectors=4))
    pc = edc_sub.precompile_many(scans, device=DEV, mode=PRE_ALL)
    res['precompile_all'] = pc; log(f'precompile_many {pc}')


def main():
    if PRE_ALL:
        precompile_job()
    for tag, cn in ARGS.get('tori', []):
        rec = dict(cluster=cn); res['tori'][tag] = rec; save()
        try:
            t0 = time.perf_counter()
            A_ = [int(v) for v in cn.split(',')]
            cl = L.LatticeCluster('kagome', (A_[0], A_[1]), (A_[2], A_[3])); N = cl.N; nup = N//2
            geo = ct.geometry(cl); G = ct.space_group(cl); H = cl.heisenberg(1.0)
            rec.update(N=N, point_ops=len(cl.point_ops()), bonds=len(geo['bonds']))
            log(f'[{tag}] {cn}: N = {N}, {len(cl.point_ops())} point operations')
            if 'k' in ARGS.get('force', {}).get(tag, {}):        # momentum of the lowest singlet given: no scan
                kpi = ARGS['force'][tag]['k']; kgs = (kpi[0]*math.pi, kpi[1]*math.pi)
                rec['scan'] = 'skipped (momentum given)'
            else:
                bl = block_scan(cl, H, nup, N, SCAN_TOL)
                with open(os.path.join(TD, f'blocks_{tag}.json'), 'w') as f:
                    json.dump(bl, f)
                fs = 1 if (N//2) % 2 == 0 else -1                # spin-flip character of even total spin
                ev = sorted((b for b in bl if b['E'] is not None and b['flip'] == fs), key=lambda b: b['E'])
                od = sorted((b for b in bl if b['E'] is not None and b['flip'] == -fs), key=lambda b: b['E'])
                Es, Et = ev[0]['E'], od[0]['E']
                pick = lambda b: dict(k=b['k'], irrep=b['irrep'], mult=b['mult'], E=b['E'], dim=b['dim'])
                rec.update(E_s=Es, E_t=Et, gap_t=Et-Es, e_s=Es/N, singlet=pick(ev[0]), triplet=pick(od[0]), n_blocks=len(bl),
                           singlets_within_1e6=[pick(b) for b in ev if b['E'] < Es+1e-6],
                           next_even=[dict(k=b['k'], irrep=b['irrep'], dE=b['E']-Es) for b in ev[1:4]],
                           next_odd=[dict(k=b['k'], irrep=b['irrep'], dE=b['E']-Es) for b in od[:4]],
                           scan_seconds=round(time.perf_counter()-t0, 1))
                log(f"[{tag}] E_s = {Es:.9f} at k/pi = {ev[0]['k']} {ev[0]['irrep']}, E_t - E_s = {Et-Es:.9f} at k/pi = {od[0]['k']} {od[0]['irrep']}, {len(bl)} blocks, {time.perf_counter()-t0:.0f} s")
                save()
                if ARGS.get('sz1'):
                    t1 = time.perf_counter()
                    b1 = block_scan(cl, H, nup+1, N, SCAN_TOL)
                    with open(os.path.join(TD, f'blocks_sz1_{tag}.json'), 'w') as f:
                        json.dump(b1, f)
                    E1 = min(b['E'] for b in b1 if b['E'] is not None)
                    rec.update(E_sz1=E1, sz1_minus_odd_flip=E1-Et, sz1_seconds=round(time.perf_counter()-t1, 1))
                    log(f'[{tag}] lowest S_z = 1 level {E1:.9f}; minus lowest odd-flip level: {E1-Et:.2e}')
                    save()
                kgs = (ev[0]['k'][0]*math.pi, ev[0]['k'][1]*math.pi)
            if not ARGS.get('scan_only'):
                rec['probe'] = probe(cl, H, nup, N, kgs, G, tag)
                if 'E_s' in rec:
                    rec['probe']['E0_minus_scan'] = rec['probe']['E0']-rec['E_s']
                log(f"[{tag}] chi_E = {rec['probe']['chi_E']:.8f}, chi_max = {rec['probe']['chi_max']:.8f}, chi_min = {rec['probe']['chi_min']:.8f}, "
                    f"sum rule {rec['probe']['sum_rule_m1']['relative_error']:.1e}")
            rec['seconds'] = round(time.perf_counter()-t0, 1)
        except Exception:
            rec['error'] = traceback.format_exc()[-1500:]
            log(f'[{tag}] ERROR ' + rec['error'])
            freemem()
        save()
    res['status'] = 'done'; save()
    print('done')


if __name__ == '__main__':
    main()
