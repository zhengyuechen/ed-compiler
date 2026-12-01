#!/usr/bin/env python3
"""Optimisation of a torus state inside one class of the half translation T = T2^2 (two rows along a2) .

Why.  On the 48-site torus the K = 2 sector holds the M and Lambda momenta; T is +1 on M and -1 on Lambda.  The (j, k) DMRG
triplets of su2_far.py are even M/Lambda mixtures, so their Lambda part is only a projection.  Here the Lambda part is
optimised directly with T kept exactly.

Construction (fold order, L = 4 rows: T is the reversal of the layer chain, see su2_to_u1.half_translation).
  1. psi: a saved (j, k) state converted to the (S_z, k) engine (su2_to_u1.convert); T psi = phi |G>.
  2. Phi = psi + G (edc_dmrg_combine.combine, exact direct sum), centre moved to the middle bond h = n/2 with no truncation.
     Its left basis {L_a} at bond h spans the left parts of psi and of T psi.
  3. Right half = the T image of the left half: the frozen mirror tool applied to Q Phi (su2_to_u1.t_image pieces).  The state
         Psi(C) = sum_ab C_ab |L_a> |R_b>,   |R_b> = mirror image of |L_b>
     maps under T to Psi(C') with C'_i = lambda_i C_ibar^T (block i = bond label (m, k), ibar = (nup - m, K - k)), lambda_i = s
     exp(2 pi i (K - 2 k_i) / c); the formula is tested by [H_C, T_C] = 0 and the physical sign s by <T> on the result.
     Both psi and T psi lie in this space, so the lowest level of each T class here is at or below the projection of psi.
  4. Lanczos for the lowest level of H_C (H restricted to the centre C, through the engine's own product at layer h) in each
     class T_C C = +-C.  Every result is a variational upper bound for the lowest level of that class in the (S_z = 1, K) sector.
  5. Checks on the result: energy from the engine, <T> with the validated tool, S(S+1) = <S^- S^+> + 2 (cross_k overlaps).

    lambda_opt.py check24 [D=..]          24-site torus (2,0),(0,4), S = 1, K = 0: classes against exact diagonalisation
    lambda_opt.py state.pkl [maxit=..]    a state saved by su2_far.py ladder ... save="""
import sys, os, pickle, time, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', '..', 'dmrg'), os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', '..'), os.path.join(HERE, '..', '..', '..', 'gapcert')):
    sys.path.insert(0, p)
import numpy as np
import edc_dmrg as ed
import edc_dmrg_state as st
import edc_dmrg_combine as cb
import su2_to_u1 as cv
import su2_far as sf
import cross_k as ck
from torus_layers import kagome_torus

_p = ed._p


def middle_basis(eng, model, lat, c, L, t, log, tau=None, keep=None):
    """Steps 1-3: (Phi engine with centre at h, mirror engine Mi of Q Phi, phi, energy of Phi).
    tau = None: Phi = psi + G (both classes, bond sizes doubled, no truncation).  tau = +-1, keep = number of states: Phi = psi + tau T psi
    = 2 P_tau psi, whose Schmidt bases at bond h are T-covariant, truncated to `keep` states per bond on the way to h (the
    space then holds the truncated projection, not the exact one; the discarded weight is logged)."""
    n = model.n; h = n//2; nup, K = int(eng.bond[n].m[0]), int(eng.bond[n].k[0])
    G, phi, d = cv.t_image(eng, model, lat, c, L, t)
    tmp = ed.DMRG(model, nup, K); dims, T, norm = cb.combine(tmp, [eng, G], [1.0, 1.0 if tau is None else tau*phi])
    P = ed.DMRG(model, nup, K); st.install(P, dims, T, 0, True); P.stats['truncation'] = 0.0
    for r in range(h):
        P.move_right(r, keep or 10**9, 0.0)
    assert st.canonical(P)['centre'] == h; Ephi = st.energy(P, h)[0]; tr = P.stats['truncation']
    eq, _ = cv.q_signed(P, model, c, L, t); Mi = cv.mirror_u(eq, model, cv.perm_u(model, lat, c, L))
    log(f'  middle bond {h}: psi {int(eng.bond[h].dims.sum())} states, Phi{"" if tau is None else f" (class {tau:+d})"} {int(P.bond[h].dims.sum())} states, '
        f'energy of Phi {Ephi:.10f}, discarded weight {tr:.1e}; mirror centre {st.canonical(Mi)["centre"]}')
    return P, Mi, phi, Ephi


class Centre:
    """The space of C and the products on it."""
    def __init__(self, P, Mi, model, c):
        n = model.n; h = n//2; self.h = h; self.model = model; b = P.bond[h]; nup, K = int(P.bond[n].m[0]), int(P.bond[n].k[0])
        dP = b.dims.copy(); dM = Mi.bond[h].dims.copy(); self.dims = [b.dims.copy() for b in P.bond[:h+1]] + [Mi.bond[r].dims.copy() for r in range(h+1, n+1)]
        self.bh = ed.Bond(list(zip(b.m.tolist(), b.k.tolist())), model.mod, model.lat.N); self.bh.dims[:] = dP
        self.pn = ed.Plan(model, h, self.bh, Mi.bond[h+1]); pi = Mi.plan[h]; Bh = np.asarray(st._host(Mi.M[h]))
        self.blocks = []; off = 0; self.B = {}
        for i in range(b.n):
            if not dP[i] or not dM[i] or not self.pn.C[i]:
                continue
            assert int(pi.C[i]) == int(self.pn.C[i]) and int(pi.DL[i]) == int(dM[i])
            self.B[i] = Bh[int(pi.Moff[i]):int(pi.Moff[i+1])].reshape(int(dM[i]), int(pi.C[i]))
            self.blocks.append((i, off, int(dP[i]), int(dM[i]))); off += int(dP[i])*int(dM[i])
        # pairing i <-> ibar (blocks whose partner is empty are dropped: T maps them out of the space) and the factor lambda_i
        bar = lambda i: int(b.lookup(np.array([nup - int(b.m[i])]), np.array([(K - int(b.k[i])) % model.mod]))[0])
        have = {i for i, o, a, bb in self.blocks}; dropped = [i for i in have if bar(i) not in have]
        blocks = [(i, a, bb) for i, o, a, bb in self.blocks if bar(i) in have]; self.blocks = []; off = 0
        for i, a, bb in blocks:
            self.blocks.append((i, off, a, bb)); off += a*bb
        self.dropped = dropped
        self.size = off; self.where = {i: (o, a, bb) for i, o, a, bb in self.blocks}
        self.pair = {}; self.lam = {}
        for i, o, a, bb in self.blocks:
            ib = bar(i)
            assert self.where[ib][1] == bb and self.where[ib][2] == a
            self.pair[i] = ib; z = np.exp(2j*np.pi*(K - 2*int(b.k[i]))/c); assert abs(z.imag) < 1e-12; self.lam[i] = float(z.real)
        # the full tensors: left half of P, layer h from C, right half of Mi
        self.tensors = [np.asarray(st._host(P.M[r]), dtype=np.float64).copy() for r in range(h)] + [None] + \
                       [np.asarray(st._host(Mi.M[r]), dtype=np.float64).copy() for r in range(h+1, n)]

    def embed(self, x):
        M = np.zeros(self.pn.size)
        for i, o, a, bb in self.blocks:
            M[int(self.pn.Moff[i]):int(self.pn.Moff[i+1])] = (x[o:o+a*bb].reshape(a, bb) @ self.B[i]).ravel()
        return M

    def restrict(self, M):
        x = np.zeros(self.size)
        for i, o, a, bb in self.blocks:
            x[o:o+a*bb] = (M[int(self.pn.Moff[i]):int(self.pn.Moff[i+1])].reshape(a, -1) @ self.B[i].T).ravel()
        return x

    def tmap(self, x, s=1.0):
        y = np.empty_like(x)
        for i, o, a, bb in self.blocks:
            ib = self.pair[i]; ob, ab, bbb = self.where[ib]
            y[o:o+a*bb] = (s*self.lam[i])*x[ob:ob+ab*bbb].reshape(ab, bbb).T.ravel()
        return y

    def engine(self, x, P, environments=True):
        n = self.model.n; nup, K = int(P.bond[n].m[0]), int(P.bond[n].k[0]); E = ed.DMRG(self.model, nup, K)
        T = list(self.tensors); T[self.h] = self.embed(x/np.linalg.norm(x)); st.install(E, self.dims, T, self.h, environments)
        return E


def lanczos(mv, proj, x0, maxit, tol, log, label):
    """Lowest eigenpair of mv in the range of the projector proj (full re-orthogonalisation)."""
    v = proj(x0); v = v/float((v @ v)**0.5); V = [v]; al = []; be = []; E = None; t0 = time.perf_counter()
    for it in range(maxit):
        w = proj(mv(V[-1])); a = float(V[-1] @ w); al.append(a); w -= a*V[-1]
        if be:
            w -= be[-1]*V[-2]
        for u in V:
            w -= float(u @ w)*u
        bnorm = float((w @ w)**0.5); ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
        res = bnorm*abs(y[-1])
        if it % 10 == 0 or res < tol:
            log(f'    {label} Lanczos {it+1}: E = {E:.10f}, residual {res:.1e}, {time.perf_counter()-t0:.0f} s')
        if res < tol or bnorm < 1e-12:
            break
        be.append(bnorm); V.append(w/bnorm)
    x = sum(float(c)*u for c, u in zip(y, V)); return E, x/float((x @ x)**0.5), len(al)


def spin_squared(E, model):
    """S(S+1) of the state of engine E (S_z = 1 sector assumed for the +2): <S^- S^+> over all layer pairs, plus S_z (S_z + 1)."""
    S = ck.State(ed, model, E); pr = ck.Pair(S, S); n = model.n; mod = model.mod; nrm = float(np.real(pr.value)); tot = 0.0
    up = []; dn = []
    for r in range(n):
        kd = model.kinds[model.site_kind[r]]; O = None
        for a in range(kd.n):
            O = kd.op('+', a) if O is None else O + kd.op('+', a)
        O = O.tocsr(); up.append(ck.layer_op(kd, O, (1, 0), mod)); dn.append(ck.layer_op(kd, O.conj().T.tocsr(), (-1, 0), mod))
        kd2 = kd; same = ck.layer_op(kd2, (O.conj().T @ O).tocsr(), (0, 0), mod)
        tot += float(np.real(pr.close(pr.step(pr.OL[r], (0, 0), r, same), r + 1)))
    for r in range(n):
        Ed = pr.step(pr.OL[r], (0, 0), r, dn[r])
        for r2 in range(r + 1, n):
            val = pr.close(pr.step(Ed, (-1, 0), r2, up[r2]), r2 + 1); tot += 2.0*float(np.real(val))
            Ed = pr.step(Ed, (-1, 0), r2, None)
    Sz = int(E.bond[n].m[0]) - model.lat.N//2
    return tot/nrm + Sz*(Sz + 1)


def optimise(eng, model, lat, c, L, t, maxit, tol, log, out, gpu=False, keep=None):
    if not keep:
        P, Mi, phi, Ephi = middle_basis(eng, model, lat, c, L, t, log)
        return solve_classes(P, Mi, (+1, -1), model, lat, c, L, t, maxit, tol, log, out, gpu)
    res = {}
    for tau in (-1, +1):
        P, Mi, phi, Ephi = middle_basis(eng, model, lat, c, L, t, log, tau, keep); o = {}
        r = solve_classes(P, Mi, (tau,), model, lat, c, L, t, maxit, tol, log, o, gpu); r[tau]['E_truncated_projection'] = Ephi
        res.update(r); out.setdefault('per_class', {})[str(tau)] = o
        del P, Mi
    out['classes'] = {str(k): v for k, v in res.items()}
    return res


def solve_classes(P, Mi, taus, model, lat, c, L, t, maxit, tol, log, out, gpu=False):
    n = model.n; h = n//2; t0 = time.perf_counter(); X = Centre(P, Mi, model, c)
    log(f'  centre space: {X.size} numbers in {len(X.blocks)} blocks ({len(X.dropped)} blocks without partner dropped); {time.perf_counter()-t0:.0f} s')
    E0 = X.engine(np.random.default_rng(0).standard_normal(X.size), P)            # environments of the fixed halves
    p = E0.plan[h]; nprod = [0]
    if gpu:                                                            # the product of the validated torus GPU path (gpu_far.ProductFar)
        import cupy as cp, gpu_far as gf
        nup, K = int(P.bond[n].m[0]), int(P.bond[n].k[0]); EG = gf.DMRGFar(model, nup, K)
        Tn = list(X.tensors); Tn[h] = np.asarray(E0.M[h]); st.install(EG, X.dims, Tn, h, True); prod = gf.ProductFar(EG, h, {})
        Bd = {i: cp.asarray(B) for i, B in X.B.items()}; Moff = [int(o) for o in X.pn.Moff]
        vh = np.random.default_rng(5).standard_normal(p.size); wh = np.zeros(p.size); U = np.empty(p.size); oU = np.empty(p.size)
        E0.lib.heff(p.ref, *[_p(a) for a in (E0.LH[h], E0.GL[h], E0.RH[h+1], E0.GR[h+1], E0.Q[h], E0.P[h+1])], _p(vh), _p(wh), _p(U), _p(oU))
        dv = cp.asnumpy(prod.apply(cp.asarray(vh))); log(f'  GPU product against the host product at layer {h}: max relative difference {np.abs(dv - wh).max()/np.abs(wh).max():.1e}')
        del E0; xp = cp; out['device'] = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()

        def mv(x):
            M = cp.zeros(p.size)
            for i, o, a, bb in X.blocks:
                M[Moff[i]:Moff[i+1]] = (x[o:o+a*bb].reshape(a, bb) @ Bd[i]).ravel()
            w = prod.apply(M); y = cp.zeros(X.size)
            for i, o, a, bb in X.blocks:
                y[o:o+a*bb] = (w[Moff[i]:Moff[i+1]].reshape(a, -1) @ Bd[i].T).ravel()
            nprod[0] += 1
            return y
    else:
        xp = np; U = np.empty(p.size); oU = np.empty(p.size); ptr = [_p(a) for a in (E0.LH[h], E0.GL[h], E0.RH[h+1], E0.GR[h+1], E0.Q[h], E0.P[h+1])]

        def mv(x):
            M = X.embed(x); w = np.zeros(p.size); E0.lib.heff(p.ref, *ptr, _p(M), _p(w), _p(U), _p(oU)); nprod[0] += 1
            return X.restrict(w)
    rng = np.random.default_rng(1); v = xp.asarray(rng.standard_normal(X.size))
    c1 = float(xp.linalg.norm(mv(X.tmap(v)) - X.tmap(mv(v)))/xp.linalg.norm(mv(v))); tt = float(xp.linalg.norm(X.tmap(X.tmap(v)) - v)/xp.linalg.norm(v))
    log(f'  checks of the T map on the centre: |T_C^2 v - v| / |v| = {tt:.1e}, |[H_C, T_C] v| / |H_C v| = {c1:.1e}')
    out['checks'] = dict(TT=tt, commutator=c1)
    res = {}
    for tau in taus:
        proj = lambda x, tau=tau: 0.5*(x + tau*X.tmap(x))
        E, x, its = lanczos(mv, proj, xp.asarray(rng.standard_normal(X.size)), maxit, tol, log, f'T_C = {tau:+d}')
        x = cp.asnumpy(x) if gpu else x; Ex = X.engine(x, P); Eng = st.energy(Ex, h)[0]
        G, ph, d = cv.t_image(Ex, model, lat, c, L, t)
        Sa, Sb = ck.State(ed, model, Ex), ck.State(ed, model, G); Tv = ph*float(np.real(ck.Pair(Sa, Sb).value))/float(np.real(ck.Pair(Sa, Sa).value))
        s2 = spin_squared(Ex, model)
        log(f'  class T_C = {tau:+d}: Lanczos {E:.10f} ({its} steps), engine {Eng:.10f}, <T2^2> = {Tv:+.8f}, S(S+1) = {s2:.6f}; {time.perf_counter()-t0:.0f} s')
        res[tau] = dict(E=E, E_engine=Eng, T=Tv, S2=s2, steps=its)
    out['classes'] = {str(k): v for k, v in res.items()}; out['products'] = nprod[0]; out['seconds'] = time.perf_counter() - t0
    if gpu:
        out['device_peak_GiB'] = cp.get_default_memory_pool().total_bytes()/2**30; del prod, EG; cp.get_default_memory_pool().free_all_blocks()
    return res


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a); args = [a for a in sys.argv[1:] if '=' not in a]
    log = lambda s: print(s, flush=True); maxit = int(kw.get('maxit', 300)); tol = float(kw.get('tol', 1e-7))
    if args[0] == 'check24':
        lat = kagome_torus(2, 4, ed=ed); smodel = sf.SU2ModelFar(lat); D = int(kw.get('D', 40)); out = dict(lattice=lat.name, D=D)
        E, e2, rows, _ = sf.run(lat, D, 2, 0, sweeps=6, extra=4, log=lambda s: None)
        eng, model = cv.convert(dict(T=e2.T, Dims=e2.D, labels=e2.labels, S2=2, K=0), lat, smodel)
        T0, _ = cv.half_translation(eng, model, lat, 2, 4, 0); P = cv.projected(eng, model, lat, 2, 4, 0)
        log(f'24 sites, S = 1, K = 0, {D} multiplets: DMRG {E:.10f}, <T2^2> = {T0.real:+.6f}; projections: T = +1 {P["E_plus"]:.10f} (weight {P["w_plus"]:.4f}), '
            f'T = -1 {P["E_minus"]:.10f} (weight {P["w_minus"]:.4f}).  Exact: lowest T = +1 -10.444476781 (k = (0, 1/2)), lowest T = -1 -10.396549965 (k = (0, 1/4), (0, 3/4))')
        out['dmrg'] = dict(E=E, T=T0.real, proj=P); optimise(eng, model, lat, 2, 4, 0, maxit, tol, log, out)
        json.dump(out, open(kw.get('out', 'lambda24.json'), 'w'), indent=1, default=float)
        sys.exit()
    S = pickle.load(open(args[0], 'rb')); lat = kagome_torus(S['c'], S['L'], S['t'], ed=ed); t0 = time.perf_counter()
    eng, model = cv.convert(S, lat); log(f'{os.path.basename(args[0])}: (j, k) energy {S["E"]:.10f}, after conversion {st.energy(eng, 0)[0]:.10f}; {time.perf_counter()-t0:.0f} s')
    out = dict(state=os.path.basename(args[0]), E=S['E'], D=S['D'], S2=S['S2'], K=S['K'])
    keep = int(kw['keep']) if 'keep' in kw else None; out['keep'] = keep
    optimise(eng, model, lat, S['c'], S['L'], S['t'], maxit, tol, log, out, gpu=bool(int(kw.get('gpu', 0))), keep=keep)
    json.dump(out, open(kw.get('out', os.path.basename(args[0]).replace('.pkl', '_lambda.json')), 'w'), indent=1, default=float)
