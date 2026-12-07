#!/usr/bin/env python3
"""Probe-started spectra in the excitation space of the uniform-MPS engine.

A probe is a sum of single-layer operators over the unit cell, O(p) = sum_n e^{ipn} sum_l O_l(n) (for example
sum_i c_i S^+_i: cell total spin, sublattice combinations).  With A_C on layer l, O_l(n)|psi> is the tangent vector with
B_l = O_l A_C(l) on layer l of cell n, so O(p)|psi> = |Phi_p(B~)> lies in the tangent space at momentum p.  Its left-gauge
representative (the coordinates of edc.umps.excitations.ExcitationGPU) is
    y_l = P_l (B~_l + LB_l A_R(l)),     LB: overlap environment (bra A_L, ket A_R relabelled, B~ to the left),
    (1 - e^{-ip} T) LB_0 = e^{-ip} X_L,  X_{l+1} = A_L(l)^T (X_l A_R(l) + B~_l),  X_0 = 0
(terms with B~ to the right vanish: A_L^T y = 0).  Then, per unit cell and exactly for the MPS |psi>,
    |y|^2      = S(p) = sum_r e^{ipr} <O_0^+ O_r>                         (sigma != 0)
    <y|H_eff|y> = <psi|O(p)^+ (H - E_0) O(p)|psi> / N                      (first moment)
Lanczos started at y/|y| with ExcitationGPU.apply gives the spectral function of the probe in the excitation space:
poles omega_j, weights w_j = |y|^2 |s_j(0)|^2 (sum_j w_j = |y|^2), and B(t) = sum_j w_j e^{-i omega_j t} / sum_j w_j.

Independent checks from the ground state alone (host blocks, no excitation code): structure_factor_host (the correlation
sum S(p)) and first_moment_total (half the double commutator <[O^+, [H, O]]> for the cell total spin; only bonds that
cross the cell boundary contribute; isotropic Heisenberg couplings).

    import edc.umps.probe as pr
    ops = pr.linear_ops(cell, coeffs, '+')             # coeffs[l][a]: coefficient of S^+ on spin a of cell layer l
    y, info = pr.source(ex, u, ops, p)                 # ex = ExcitationGPU(psi, (1, dq)), u: host umps.Uniform of psi
    lz = pr.lanczos(ex, y, p, m=200); w, wt = pr.poles(lz); B = pr.autocorrelation(w, wt, t)

Tests: explore/kagome_inf/probe_run.py check=1 (YC4 / YC8 small D)."""
import time
import numpy as np
import scipy.sparse as sp
import cupy as cp
import edc.umps.vumps as ug
import edc.umps.excitations as xg


class HostBackground:
    """What ExcitationGPU reads from its background (geo, dims, plans, A_C, A_L, A_R, C as blocks), served from the host
    copy (umps.Uniform): the card holds one copy of the background, not two (as region_test.py hostbg=1)."""
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


# ---------------------------------------------------------------- operators
def _op_blocks(qb, nz, shift, mod):
    """Non-zeros (out, in, value) of a layer operator -> {q: (q + shift, complex matrix)} on the relative labels qb."""
    o, i, v = nz; out = {}
    for q, idx in qb.items():
        sel = (i >= idx[0]) & (i <= idx[-1])
        if not sel.any():
            continue
        q2 = (q[0]+shift[0], (q[1]+shift[1]) % mod); tgt = qb[q2]       # sparse blocks: 18-spin layers have blocks up to 8110 (dense: > 100 GB)
        out[q] = (q2, sp.csr_matrix((v[sel], (o[sel]-tgt[0], i[sel]-idx[0])), shape=(len(tgt), len(idx))))
    return out


def linear_ops(cell, coeffs, comp='+', dq=0):
    """O_l = sum_a coeffs[l][a] S^comp_a on every cell layer l, as blocks {q: (q2, matrix)} with label shift (dm, dq)
    (dm = +1, -1, 0 for comp = '+', '-', 'z'); coeffs[l] None or zero: no operator on layer l."""
    dm = {'+': 1, '-': -1, 'z': 0}[comp]; nzs = []
    for l in range(cell.L):
        c = coeffs[l]
        if c is None or not np.any(c):
            nzs.append(None); continue
        kd = cell.kind[l]; O = None
        for a, ca in enumerate(c):
            if ca:
                t = ca*kd.op(comp, a); O = t if O is None else O + t
        nzs.append(kd.transform(O, dm, dq))
    # one phase for the whole operator: real if every layer is real up to rounding of a numerical layer basis (12-spin dense
    # bases: ~1e-13); -i O if every layer is purely imaginary (odd under the reflection of the layer basis, e.g. S_A - S_B where
    # it swaps A and B: same weights and B(t), real arithmetic); complex otherwise
    vals = [z[2] for z in nzs if z is not None and len(z[2])]; big = max(float(np.abs(v).max()) for v in vals) if vals else 1.0
    if all(np.abs(np.imag(v)).max() <= 1e-10*max(1.0, big) for v in vals):
        nzs = [None if z is None else (z[0], z[1], np.real(z[2])) for z in nzs]
    elif all(np.abs(np.real(v)).max() <= 1e-10*max(1.0, big) for v in vals):
        nzs = [None if z is None else (z[0], z[1], np.imag(z[2])) for z in nzs]
    return [None if z is None else _op_blocks(cell.q[l], z, (dm, dq), cell.mod) for l, z in enumerate(nzs)]


def dagger_ops(ops):
    """Blocks of O^+ from blocks of O."""
    out = []
    for op in ops:
        if not op:
            out.append(None); continue
        out.append({q2: (q, M.conj().T) for q, (q2, M) in op.items()})
    return out


# ---------------------------------------------------------------- source vector
def _flat(ex, l, bl):
    geo = ex.geo; f = lambda part: ug.flat(geo, l, ex.PX[l], ex.bN[l], {k: part(v) for k, v in bl.items()})
    re = f(np.real)
    if all(not np.any(v.imag) for v in bl.values()):
        return re
    return re + 1j*f(np.imag)


def tilde(ex, u, ops):
    """B~_l = O_l A_C(l) in the layout of ex (plan PX: left labels of the background, right labels shifted by sigma),
    checked against the norm of the host blocks (a label outside the layout would be dropped silently)."""
    out = []
    for l in range(ex.L):
        bl = {}
        if ops[l]:
            for (i, q), A in u.AC[l].items():
                hit = ops[l].get(q)
                if hit is None:
                    continue
                q2, M = hit; Di, nq, Dj = A.shape; X = np.asarray(M @ A.transpose(1, 0, 2).reshape(nq, Di*Dj)).reshape(M.shape[0], Di, Dj).transpose(1, 0, 2); k = (i, q2)
                bl[k] = bl[k] + X if k in bl else X
        f = _flat(ex, l, bl) if bl else cp.zeros(ex.n_layer[l])
        if cp.iscomplexobj(f) and float(cp.abs(f.imag).max()) <= 1e-10*float(cp.abs(f).max()):
            f = cp.ascontiguousarray(f.real)                            # imaginary rounding only: kept real (half the memory, real grouped steps)
        nh = float(np.sqrt(sum(np.vdot(X, X).real for X in bl.values()))); nd = float(cp.linalg.norm(f))
        assert abs(nh - nd) <= 1e-10*max(1.0, nh), f'layer {l}: blocks of O A_C outside the excitation layout ({nh} on the host, {nd} placed)'
        out.append(f)
    return out


def _transfer(ex, l, X, B=None):
    """X A_R(l) + B in the M layout of plan PX (bra A_L side still open); X: bond-l blocks D x D_s."""
    TX = ex.TX[l]; dt = X.dtype if B is None else np.result_type(X.dtype, B.dtype)
    phi = cp.zeros(TX.n, dtype=dt) if B is None else B.astype(dt, copy=True); ARs = ex.ARs[l]
    for v in ex.VL[l]:
        if v['Dn'] and v['Ds']:
            o = phi[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C'])
            o += X[v['LB']:v['LB']+v['Dn']*v['Ds']].reshape(v['Dn'], v['Ds']) @ ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C'])
    return phi


def _close(ex, l, phi):
    """A_L(l)^T phi -> bond l+1 blocks D x D_s."""
    TX = ex.TX[l]; pU = xg.m2u(TX, phi); n1 = (l+1) % ex.L; out = cp.zeros(int(ex.oLB[n1][-1]) or 1, dtype=phi.dtype); UAL = ex.UAL[l]
    for v in ex.VR[l]:
        if v['Dn'] and v['Ds']:
            out[v['LB']:v['LB']+v['Dn']*v['Ds']] = (UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']).T @ pU[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])).ravel()
    return out


def source(ex, u, ops, p, tol=1e-12):
    """Left-gauge coordinates y of O(p)|psi> (ops: blocks with label shift ex.sigma, one entry per cell layer).
    Returns y (on the device) and a record: |B~|, |y|^2, GMRES residual, |(1 - P) y| removed by the projection (the A_L
    components, carried to the next layer by LB), seconds."""
    t0 = time.perf_counter(); L = ex.L; ph = np.exp(-1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph
    Bt = tilde(ex, u, ops); cplx = isinstance(ph, complex) or any(cp.iscomplexobj(b) for b in Bt)
    if cplx:
        Bt = [b.astype(cp.complex128) for b in Bt]
    X = cp.zeros(int(ex.oLB[0][-1]) or 1, dtype=Bt[0].dtype)
    for l in range(L):
        X = _close(ex, l, _transfer(ex, l, X, Bt[l]))
    reg = ex.trivial

    def lhs(v):
        Y = v
        for l in range(L):
            Y = _close(ex, l, _transfer(ex, l, Y))
        if reg:                                                        # the fixed point C projected out (as ExcitationGPU._left_envs)
            Y = Y - ex.rL*cp.vdot(ex.rL, v)
        return v - ph*Y
    rhs = ph*X
    if reg:
        rhs = rhs - ex.rL*cp.vdot(ex.rL, rhs)
    LB, res = ug.gmres(lhs, rhs, None, tol); Xl = LB; ntil = float(np.sqrt(sum(float(cp.vdot(b, b).real) for b in Bt)))
    y = cp.empty(ex.n, dtype=np.result_type(Bt[0].dtype, LB.dtype))             # assembled in place: one full vector besides B~ (large two-layer runs)
    for l in range(L):
        phi = _transfer(ex, l, Xl, Bt[l]); y[int(ex.xoff[l]):int(ex.xoff[l+1])] = phi; Bt[l] = None
        if l < L-1:
            Xl = _close(ex, l, phi)
        del phi
    del Bt; n2 = float(cp.vdot(y, y).real)
    y = ex.project(y, out=y) if not cp.iscomplexobj(y) else ex.project(y)
    norm2 = float(cp.vdot(y, y).real); leak = float(np.sqrt(max(n2 - norm2, 0.0)))  # P orthogonal: |y|^2 = |P y|^2 + |(1 - P) y|^2
    info = dict(norm_tilde=ntil, norm2=norm2, gmres_residual=float(res), removed_by_projection=leak, complex=bool(cp.iscomplexobj(y)), seconds=time.perf_counter()-t0)
    return y, info


# ---------------------------------------------------------------- probe-started Lanczos
_axpy = None


def _sub_scaled(w, a, x):
    """w -= a x in place (no temporary vector; a real)."""
    global _axpy
    if _axpy is None:
        _axpy = cp.ElementwiseKernel('T x, float64 a', 'T w', 'w = w - a * x', 'uprobe_sub_scaled')
    _axpy(x, float(a), w)


def lanczos(ex, y, p, m=200, env_tol=1e-12, log=None, host=False):
    """Three-term Lanczos (no reorthogonalisation: the continued fraction) started at y/|y| with ex.apply at momentum p.
    host = True: the previous vector waits in host memory (one vector less on the card; two copies per step).  y is
    scaled in place (no copy).  Returns dict(norm2, alpha, beta, products, seconds)."""
    t0 = time.perf_counter(); nrm = float(cp.sqrt(cp.vdot(y, y).real)); v = y; v /= nrm; vp = None; a = []; b = []
    for k in range(m):
        w = ex.apply(v, p, tol=env_tol)
        if w.dtype != v.dtype:
            w = w.astype(np.result_type(w.dtype, v.dtype))
        w = ex.project(w, out=w) if not cp.iscomplexobj(w) else ex.project(w)   # rounding off the left-gauge space would grow with the shift
        al = float(cp.vdot(v, w).real); _sub_scaled(w, al, v)
        if vp is not None:
            vd = cp.asarray(vp) if host else vp; _sub_scaled(w, b[-1], vd); del vd
        be = float(cp.linalg.norm(w)); a.append(al)
        if log and (k+1) % log == 0:
            print(f'      Lanczos step {k+1}: alpha {al:.10f}, beta {be:.3e}, {time.perf_counter()-t0:.0f} s', flush=True)
        if k == m-1 or be < 1e-12*max(1.0, abs(al)):
            break
        b.append(be); vp = cp.asnumpy(v) if host else v; w /= be; v = w; del w
    return dict(norm2=nrm**2, alpha=a, beta=b, products=len(a), seconds=time.perf_counter()-t0)


def poles(lz, m=None):
    """Poles and weights of the first m Lanczos steps (all by default)."""
    from edc.tridiag import eigh_full
    a = np.array(lz['alpha'][:m] if m else lz['alpha']); b = np.array(lz['beta'][:len(a)-1])
    if len(a) == 1:
        return a.copy(), np.array([lz['norm2']])
    th, S = eigh_full(a, b); return th, lz['norm2']*S[0]**2


def autocorrelation(th, w, t):
    """B(t) = sum_j w_j e^{-i omega_j t} / sum_j w_j on the times t."""
    t = np.asarray(t, float); return (np.exp(-1j*np.outer(t, th)) @ w)/np.sum(w)


def trusted_time(lz, t, m_short=None, eps=1e-3):
    """Largest time on the grid t up to which B(t) from all steps and from the first m_short steps (half by default)
    agree to eps (the Lanczos depth is then not what limits B(t) there)."""
    m = len(lz['alpha']); ms = m_short or max(2, m//2)
    Bl = autocorrelation(*poles(lz), t); Bs = autocorrelation(*poles(lz, ms), t); bad = np.nonzero(np.abs(Bl - Bs) > eps)[0]
    return float(t[bad[0]-1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(t[-1]))


# ---------------------------------------------------------------- checks from the ground state alone (host)
def _add(E, F):
    if E is None:
        return F
    out = dict(E)
    for k, v in F.items():
        out[k] = out[k] + v if k in out else v
    return out


def _shift(op):
    for q, (q2, M) in op.items():
        return (q2[0]-q[0], q2[1]-q[1])
    return None


def structure_factor_host(u, opp, ps, rmax=40, cut=1e-15):
    """S(p) = G(0) + sum_{r >= 1} 2 Re(e^{ipr} G(r)), G(r) = <O_0^+ O_r> (O_r: the probe on cell r), by host transfer
    steps (umps.tm_left; bra and ket A_L left of the operators, A_C at the closing layer).  Independent of the excitation
    code.  Returns (S(p) for each p, G(0 ... r_stop))."""
    import umps
    dense = lambda ops: [None if o is None else {q: (q2, M.toarray() if sp.issparse(M) else M) for q, (q2, M) in o.items()} for o in ops]
    opp = dense(opp); L = u.L; mod = u.mod; opm = dagger_ops(opp); tm = lambda E, se, Ab, Ak, op: umps.tm_left(E, se, Ab, Ak, op, mod)
    tr = lambda E: complex(sum(np.trace(v) for v in E.values()))
    sm = next(_shift(o) for o in opm if o); sp_ = next(_shift(o) for o in opp if o)
    G0 = 0j; Em = Ep = None
    for l in range(L):                                                  # same cell: O_0^+ O_0
        I = umps.eye(u.dims[l]); AC, AL = u.AC[l], u.AL[l]
        if opp[l] and opm[l]:
            comb = {q: (opm[l][q2][0], opm[l][q2][1] @ M) for q, (q2, M) in opp[l].items() if q2 in opm[l]}
            G0 += tr(tm(I, (0, 0), AC, AC, comb))
        if Em is not None and opp[l]:
            G0 += tr(tm(Em, sm, AC, AC, opp[l]))
        if Ep is not None and opm[l]:
            G0 += tr(tm(Ep, sp_, AC, AC, opm[l]))
        nm = tm(Em, sm, AL, AL, None) if Em is not None else None          # one O^+ (resp. O) inserted on an earlier layer of cell 0
        np_ = tm(Ep, sp_, AL, AL, None) if Ep is not None else None
        Em = _add(nm, tm(I, (0, 0), AL, AL, opm[l])) if opm[l] else nm
        Ep = _add(np_, tm(I, (0, 0), AL, AL, opp[l])) if opp[l] else np_
    G = [G0]; E = Em
    for r in range(1, rmax+1):
        g = 0j
        for l in range(L):
            if opp[l]:
                g += tr(tm(E, sm, u.AC[l], u.AC[l], opp[l]))
            E = tm(E, sm, u.AL[l], u.AL[l], None)
        G.append(g)
        if r > 2 and abs(G[-1]) + abs(G[-2]) < cut*abs(G0):
            break
    G = np.array(G); r = np.arange(len(G))
    S = [float((G[0] + 2*np.sum((np.exp(1j*p*r[1:])*G[1:]).real)).real) for p in ps]
    return S, G


def first_moment_total(u, cell, p):
    """Half the double commutator, (1/2) <[O^+, [H, O]]> per cell, for O = sum_n e^{ipn} S^+(cell n) and isotropic
    Heisenberg couplings: only the bond terms that cross the cell boundary (cell layer L-1 to the next cell's layer 0)
    contribute.  With Z = sum J<S^z S^z>, P = sum J<S^+_i S^-_j>, M = sum J<S^-_i S^+_j> over those bonds (i left):
    <[O^+, [H, O]]> = -4Z - M - P + e^{-ip}(2Z + P) + e^{ip}(2Z + M).  Equal to the first moment <y|H_eff|y> when |psi> is
    an eigenstate with spin-rotation and inversion symmetry (up to the background's residual)."""
    L = u.L; Z = Pp = Mm = 0.0
    for t in cell.terms[L-1]:
        val = t['cf']*u.bond_expectation(L-1, t['X'], t['Y'], t['s'])
        if t['s'][0] == 0:
            Z += val
        elif t['s'][0] == 1:
            Pp += 2*val                                                 # cf = J/2 on S^+ (x) S^-
        else:
            Mm += 2*val
    dc = -4*Z - Mm - Pp + np.exp(-1j*p)*(2*Z + Pp) + np.exp(1j*p)*(2*Z + Mm)
    return float(0.5*dc.real), dict(Z=Z, P=Pp, M=Mm, imag=float(0.5*dc.imag))
