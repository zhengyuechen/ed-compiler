#!/usr/bin/env python3
"""Spectral weight of local probes above the ground state of a kagome cluster (symmetric engine, one device).

    probe_run.py <out.json> --cluster 2,2,-2,4 --nup 18 --momentum M --probes spin:B2,chir:B2 [--steps 300]
                 [--J2 0] [--device gpu] [--load-psi file.npy] [--save-psi file.npy] [--passes 8] [--reserve 6]

For a probe O and the ground state |0> (energy E0) the spectral function is sum_n |<n|O|0>|^2 delta(w - (E_n - E0)).
A Lanczos run started from O|0> gives its poles and weights (continued fraction); the weights are quoted as fractions
of the total <0|O^+ O|0>.
Probes (patterns from bench/corr_tools.py, normalised to sum c^2 = 1, at one momentum q with 2q = 0):
  spin:<irrep>  sum_i c_i S^z_i, c the pattern of that kind on the sites;
  chir:<irrep>  sum_t c_t [(S_i x S_j)^z + (S_j x S_k)^z + (S_k x S_i)^z] over the triangles (i, j, k anticlockwise),
                c the pattern of that kind on the triangles (it changes sign under a mirror).
Sector: S_z fixed, no spin flip, and the translations T with exp(i q.T) = 1 (all of them at Gamma, half of them at M);
both the ground state (fully symmetric) and O|0> lie in its trivial sector.
The ground state comes from Lanczos runs restarted from their own Ritz vector until the residual |H psi - E psi| is
below 1e-7; --save-psi writes the vector after every pass and --load-psi continues from it (or uses it as it is).
How the operators are applied with an engine that knows two-spin models and fields only:
  D x = (H + D) x - H x for a field D = sum_i d_i S^z_i;
  (S_i x S_j)^z = -i [S_i.S_j, S^z_i], so with d constant on each sublattice (1, 0, -1) and bond weights
  w_b / (d_i - d_j) in H_c = sum_b (...) S_i.S_j:  sum_b w_b (S_i x S_j)^z = -i [H_c, D]  (b = i -> j)."""
import sys, os, json, math, time, cmath, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import edc, edc_lattices as L, edc_sub, edc_hubbard_sym as hs
import corr_tools as ct


class Subgroup:
    """A cluster that presents a subgroup of its space group (trivial irrep) to edc_sub.SubEngine."""

    def __init__(self, cl, perms):
        assert list(perms[0]) == list(range(cl.N))
        self._cl, self._perms = cl, [list(p) for p in perms]

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def group(self, k, irrep='X0', ops=None, allowed=None):
        return self._perms, [1.0]*len(self._perms), ['E']


def momentum(cl, name):
    st = next(s for s in ct.stars(cl) if s['name'] == name)
    k = st['k']
    assert all(abs(cmath.exp(2j*x)-1) < 1e-9 for x in k), 'momentum with 2q = 0 only (Gamma, M)'
    return k


def sector_perms(cl, q, G=None):
    G = G or ct.space_group(cl)
    return [p for p, (i, j), nm in G if nm == 'E' and abs(cmath.exp(1j*(q[0]*i+q[1]*j))-1) < 1e-9]


def pattern(space, kind, q):
    """Normalised pattern of one kind at the single momentum q (the first one if the irrep has several rows)."""
    cl = space.cl
    K = ct.kind_projectors(space)[kind]
    Pq = sum(math.cos(q[0]*i+q[1]*j)*space.rep(gi) for gi, (_, (i, j), nm) in enumerate(space.group) if nm == 'E')/cl.Nc
    w, U = np.linalg.eigh(Pq @ K @ Pq)
    vecs = U[:, w > 0.5]
    assert vecs.shape[1] >= 1, f'no pattern of kind {kind} at this momentum'
    v = vecs[:, 0]
    return v*np.sign(v[np.argmax(np.abs(v))]), vecs.shape[1]


def chirality_bonds(cl, geo, w_tri, d):
    """Bond weights of H_c for sum_t w_t (anticlockwise vector chirality of triangle t): {(i, j): c}."""
    c = {}
    for t, wt in zip(geo['tris'], w_tri):
        for u in range(3):
            i, j = t[u], t[(u+1) % 3]
            c[(i, j)] = wt/(d[i]-d[j])                   # symmetric in i <-> j: both w and d_i - d_j change sign
    return c


def run(cluster, nup, mom, probes, J2=0.0, steps=300, device='gpu', save_psi='', load_psi='', res=1e-7, log=print, passes=8, reserve=6):
    A_ = [int(x) for x in cluster.split(',')]
    cl = L.LatticeCluster('kagome', (A_[0], A_[1]), (A_[2], A_[3])); N = cl.N
    geo = ct.geometry(cl); G = ct.space_group(cl)
    q = momentum(cl, mom)
    perms = sector_perms(cl, q, G)
    H = cl.heisenberg(1.0, J2)
    t0 = time.perf_counter()
    e = edc_sub.SubEngine(H, nup, Subgroup(cl, perms), (0.0, 0.0), 'X0', 0, device=device, stored='partial', reserve_vectors=reserve)
    xp = e.xp
    sync = (lambda: xp.cuda.Stream.null.synchronize()) if device == 'gpu' else (lambda: None)
    assert e.real
    log(f'{N} sites, N_up = {nup}, momentum {mom} = ({q[0]/math.pi:.4f}, {q[1]/math.pi:.4f}) pi: {len(perms)} translations kept, {e.dim} states, {getattr(e, "device_gib", 0.0):.1f} GiB of tables, stored rows {getattr(e, "_st", {}).get("rows", 0) if getattr(e, "_st", None) else 0}, set-up {time.perf_counter()-t0:.0f} s')
    _, dot = hs._vec_ops(xp, True)
    t0 = time.perf_counter()
    def residual(x):
        hp = xp.zeros_like(x); e.matvec(x, hp)
        E = float(dot(x, hp).real); hp -= E*x
        return E, math.sqrt(float(dot(hp, hp).real))
    psi, E0, r0 = None, None, float('inf')
    if load_psi and os.path.exists(load_psi):
        psi = xp.asarray(np.load(load_psi))
        E0, r0 = residual(psi)
        log(f'  ground state loaded: E0 = {E0:.10f}, residual {r0:.1e}')
    attempt = 0
    while r0 >= res and attempt < passes:
        attempt += 1
        _, it1, _ = e.ground_energy(tol=1e-12, maxit=4000, rtol=1e-9, v0=psi)
        new, E0, r0 = hs.ground_state_vector(e, refine=0)
        e._lanczos = {}
        del psi
        psi = new; del new
        E0, r0 = residual(psi)
        sync()
        log(f'  pass {attempt}: {it1} steps, E0 = {E0:.10f}, residual {r0:.1e}, {time.perf_counter()-t0:.0f} s so far')
        if save_psi:
            np.save(save_psi, psi.get() if device == 'gpu' else psi)
    assert r0 < res or not probes, f'ground state not converged (residual {r0:.1e}); run again with --load-psi'
    def Hx(x):
        y = xp.zeros_like(x); e.matvec(x, y); return y
    def field_op(h):
        m = cl.heisenberg(1.0, J2)
        for i in range(N):
            m.field(i, float(h[i]))
        ap = e.operator(m)
        def D(x):
            y = xp.zeros_like(x); ap(x, y); y -= Hx(x); return y
        return D
    sp = {'spin': ct.OpSpace(cl, 'z', geo, G), 'chir': ct.OpSpace(cl, 'x', geo, G)}
    dsub = np.array([(1.0, 0.0, -1.0)[cl.where(i)[0]] for i in range(N)])
    out = []
    for pr in probes:
        typ, ir = pr.split(':')
        kind = f'{mom}:{ir}'
        c, rows = pattern(sp[typ], kind, q)
        t1 = time.perf_counter()
        if typ == 'spin':
            r = field_op(c)(psi)
        else:
            cb = chirality_bonds(cl, geo, c, dsub)
            m = edc.SpinHalfModel(N)
            for (i, j), v in cb.items():
                m.heisenberg(i, j, float(v))
            apc = e.operator(m)
            D = field_op(dsub)
            def Hc(x):
                y = xp.zeros_like(x); apc(x, y); return y
            r = Hc(D(psi)); r -= D(Hc(psi))               # [H_c, D] |0> = i K |0>
        total = float(dot(r, r).real)
        ov = float(dot(psi, r).real)
        r *= 1.0/math.sqrt(total)
        hs.lanczos(e, tol=0.0, maxit=min(steps, e.dim), v0=r, small=0)
        Aa, Bb = np.array(e._lanczos['A']), np.array(e._lanczos['B']); e._lanczos = {}
        del r
        sync()
        from scipy.linalg import eigh_tridiagonal
        m_ = len(Aa)
        th, U = eigh_tridiagonal(Aa, Bb[:m_-1])
        wts = U[0]**2
        poles = []
        for x, w in zip(th-E0, wts):
            if poles and abs(x-poles[-1][0]) < 1e-7:
                poles[-1][1] += float(w)
            else:
                poles.append([float(x), float(w)])
        out.append(dict(probe=pr, kind=kind, rows=rows, pattern=[float(x) for x in c], total=total, overlap_with_ground_state=ov,
                        steps=int(m_), poles=poles[:60], alphas=Aa.tolist(), betas=Bb.tolist(), seconds=time.perf_counter()-t1))
        low = ', '.join(f'{x:.6f}: {100*w:.2f} %' for x, w in [q_ for q_ in poles if q_[1] > 1e-8][:4])
        log(f"  {pr}: total weight {total:.6f}; lowest poles with a share above 1e-8 (energy: share) {low}; overlap with the ground state {ov:.1e}; {time.perf_counter()-t1:.0f} s")
    return dict(cluster=A_, N=N, nup=nup, J2=J2, momentum=mom, q_over_pi=[q[0]/math.pi, q[1]/math.pi], translations=len(perms), dim=int(e.dim),
                E0=E0, residual=r0, probes=out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--cluster', default='2,2,-2,4'); ap.add_argument('--nup', type=int, required=True)
    ap.add_argument('--momentum', default='G'); ap.add_argument('--probes', default='')
    ap.add_argument('--J2', type=float, default=0.0); ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--device', default='gpu'); ap.add_argument('--save-psi', default=''); ap.add_argument('--load-psi', default='')
    ap.add_argument('--passes', type=int, default=8); ap.add_argument('--reserve', type=float, default=6)
    a = ap.parse_args()
    t0 = time.perf_counter()
    res = run(a.cluster, a.nup, a.momentum, [p for p in a.probes.split(',') if p], a.J2, a.steps, a.device, a.save_psi, a.load_psi,
              log=lambda s: print(s, flush=True), passes=a.passes, reserve=a.reserve)
    res['seconds'] = time.perf_counter()-t0
    json.dump(res, open(a.out, 'w'))
    print(f"wrote {a.out} ({res['seconds']:.0f} s)")
