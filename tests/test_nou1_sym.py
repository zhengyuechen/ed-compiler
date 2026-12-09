#!/usr/bin/env python3
"""Checks of the S_z-free layout engine edc.ed.nou1 (symmetry blocks of the triangular XXZ model with V_zpm and a field
along z) against the full-space matrix of bench/ftlm/nou1_ftlm.py, CPU only (a few minutes):
  L0  the trivial-group engine element by element against dense_H; the magnetic group on the full space ([H, U_g] = 0
      with U_g = w^(a N_up) P_g, U_C3^3 = 1, the mirrors as K phi(N_up) P_S); every block Hermitian, sum mult x levels
      = 2^N, and the block matrix element by element against <b_c|H'|b_a> with b_a built from the group's definition;
  L1a the trivial-group engine vector by vector against the full-space run (same start vectors): Z, M, M^2 of every
      vector at T = 0.2, 0.5, 1, 3;
  L1b every block: the union of the levels against the full spectrum, sum over blocks of Tr(e^{-H/T} M^p) against the
      full space, and per vector the Krylov estimates of Z, M, M^2 against dense functions of the block (real form too);
  L1c lambda = 0: the M-sliced run at h = 0 against direct runs at h with the same start vector, and against dense;
  and the driver end to end: nou1_ftlm.py --sym all --dense / FTLM through nou1_post.py against the full-space dense run.
Clusters: 9 sites (3,0),(0,3) (odd N, C3 and mirrors), 12 sites (2,2),(-2,4) (C3 and mirrors), and the 12-site cluster
with only translations and the inversion (no C3, no antiunitary element: the case of the 30-site torus), with and
without the mirrors.  Prints one line per check, exit 1 on any failure."""
import json, math, os, subprocess, sys, tempfile, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'bench', 'ftlm'))
import edc.lattice.clusters as L
import edc.ed.nou1 as E
import nou1_ftlm as F
import nou1_post as Q
ALPHA = 0.595; TS = (0.2, 0.5, 1.0, 3.0); NL = 160
FAILS = []; NCHK = [0]

def check(name, value, tol):
    NCHK[0] += 1; ok = bool(np.isfinite(value) and value <= tol)
    print(f'{"PASS" if ok else "FAIL"}  {name}: {value:.2e} (tol {tol:.0e})', flush=True)
    if not ok:
        FAILS.append(name)

def full_H(cl, lz, hz):
    return F.dense_H(cl.N, *F.terms(cl, ALPHA, 0.0, lz, hz, 0.0))

def perm_matrix(N, perm, phase=None):
    """U |s> = phase(n_up(s)) |perm s> on the full space"""
    idx = np.arange(1 << N); img = np.zeros_like(idx)
    for t in range(N):
        img |= ((idx >> t) & 1) << int(perm[t])
    nup = np.array([bin(s).count('1') for s in range(1 << N)])
    U = np.zeros((1 << N, 1 << N), complex); U[img, idx] = 1.0 if phase is None else phase(nup)
    return U

def krylov(th, w, aM, aM2, Tq, e0):
    g = np.exp(-(np.asarray(th) - e0)/Tq); return np.array([g @ np.asarray(w), g @ np.asarray(aM), g @ np.asarray(aM2)])

def rel(a, b):
    return float(np.max(np.abs(a - b)/np.maximum(np.abs(b), 1e-300)))

def rel3(a, ref, N, zfloor=0.0):
    """relative deviation of (Z, M, M^2) estimates; a component far below its natural size Z (N/2)^p is measured
    against 1e-3 of that size.  zfloor (start vectors in one N_up sector): the denominator is at least
    zfloor (N/2)^p, zfloor = Z_b(T) / D_b, what an unstratified unit vector of the block sees on average"""
    ref = np.asarray(ref); p = np.array([1.0, N/2, (N/2)**2])
    den = np.maximum(np.maximum(np.abs(ref), 1e-3*abs(ref[0])*p), zfloor*p)
    return float(np.max(np.abs(np.asarray(a) - ref)/den))

def explicit_block(eng, Hp):
    """<b_c|H'|b_a> with b_a = psi of the unit row a from the definition psi(g s_a) = w^-e psi(s_a) (unitary g),
    w^e conj psi(s_a) (antiunitary), psi(s_a) = sqrt(stabiliser) x; rows that are not self-conjugate only.  Returns
    (matrix, basis [(row, part)], largest | |b|^2 / |G| - 1 |)."""
    N = eng.N; keys = eng.keys[:eng.dim].astype(np.int64); nup = eng.nup[:eng.dim].astype(np.int64); rr = eng.realrow[:eng.dim].astype(bool)
    perms, Mr = eng._perms, eng.Mr; ng = len(perms)
    def image(g, s):
        return sum(((s >> t) & 1) << int(perms[g][t]) for t in range(N))
    basis = [(a, 0) for a in range(eng.dim) if not rr[a]] + ([(a, 1) for a in range(eng.dim) if not rr[a]] if eng.antiunitary else [])
    if not eng.antiunitary:
        basis = [(a, 0) for a in range(eng.dim)]
    Bm = np.zeros((1 << N, len(basis)), complex); worst = 0.0
    for j, (a, part) in enumerate(basis):
        s = int(keys[a]); n = int(nup[a]); imgs = [image(g, s) for g in range(ng)]; st = sum(1 for x in imgs if x == s)
        x0 = math.sqrt(st)*(1.0 if part == 0 else 1j)
        for g in range(ng):
            e = (int(eng._mc0[g]) + n*int(eng._tw[g])) % Mr
            Bm[imgs[g], j] = np.exp(-2j*np.pi*e/Mr)*x0 if not eng._anti[g] else np.exp(2j*np.pi*e/Mr)*np.conj(x0)
        nrm = np.vdot(Bm[:, j], Bm[:, j]).real; worst = max(worst, abs(nrm/ng - 1)); Bm[:, j] /= math.sqrt(nrm)
    A = Bm.conj().T @ Hp @ Bm
    return (A.real if eng.antiunitary else A), basis, worst

def engines(cl, ops, real_form, lz, hz, nosym=False):
    out = []
    for b in E.blocks(cl, ops, nosym=nosym):
        e = E.NoU1LayoutEngine(cl, b['k'], b['irrep'], ops=ops, real_form=real_form, nosym=nosym, alpha=ALPHA, hz=hz, lzpm=lz)
        out.append((b, e))
    return out

def block_vector_checks(name, eng, seed, nsel=-1, floor=True):
    """per vector: Krylov Z, M, M^2 against dense functions of the block (same vector); a vector in one N_up sector
    (nsel >= 0) is measured with the floor Z_b(T) / D_b of rel3, Z_b = Tr_b e^{-(H - e0)/T}, D_b the levels of the block"""
    x = eng.start_vector(seed, nsel); xh = x.copy(); xh /= math.sqrt(eng.dot(xh, xh).real)
    A, B, d1, d2 = eng.lanczos_obs(x, NL); rec = E.ftlm_record(A, B, d1, d2, eng.antiunitary)
    Hm, m, basis = eng.dense(); Ev, U = np.linalg.eigh(Hm)
    if eng.antiunitary:
        rvec = np.array([xh[a].real if p == 0 else xh[a].imag for a, p in basis])
    else:
        rvec = xh
    c = U.conj().T @ rvec; cm1 = U.conj().T @ (m*rvec); cm2 = U.conj().T @ (m*m*rvec); worst = 0.0
    for Tq in TS:
        e0 = min(Ev.min(), min(rec['theta'])); f = np.exp(-(Ev - e0)/Tq)
        ex = np.array([np.sum(np.abs(c)**2*f), np.sum(np.conj(c)*f*cm1).real, np.sum(np.conj(c)*f*cm2).real])
        kr = krylov(rec['theta'], rec['w'], rec['aM'], rec['aM2'], Tq, e0)
        worst = max(worst, rel3(kr, ex, eng.N, f.sum()/len(Ev) if (nsel >= 0 and floor) else 0.0))
    return worst

def L0_group(cl, tag):
    N = cl.N; dirs, _ = E.bond_table(cl)
    for lz, hz in ((0.2, 0.7324), (-0.37, 0.0)):
        H = full_H(cl, lz, hz); scale = np.abs(H).max(); worst = 0.0; worst3 = 0.0; info = []
        for name in cl.point_ops():
            perm = cl.point_perm(name)
            if name == 'E' or name.startswith('R'):
                c = E._ratio(dirs, perm, False); a = (-c) % 3
                U = perm_matrix(N, perm, lambda n, a=a: np.exp(2j*np.pi*((a*n) % 3)/3)); worst = max(worst, np.abs(H @ U - U @ H).max()/scale)
                if name == 'R2':
                    info.append(f'a(R2) = {a}'); worst3 = max(worst3, np.abs(U @ U @ U - np.eye(1 << N)).max())
                    check(f'L0 {tag} design: C3 = exp(+i 2 pi N_up / 3) R2 (a = 1)', float(a != 1), 0.5)
            else:                                              # Theta = K U, U = exp(i (pi + 2 pi c/3) N_up) P_S: conj(U H U^+) = H
                c = E._ratio(dirs, perm, True)
                U = perm_matrix(N, perm, lambda n, c=c: np.exp(1j*(np.pi + 2*np.pi*c/3)*n))
                worst = max(worst, np.abs((U @ H @ U.conj().T).conj() - H).max()/scale)
                if name == 'S0':
                    info.append(f'c(S0) = {c}')
                    check(f'L0 {tag} design: Theta = K (-1)^N_up sigma_y commutes with H (c = 0)', float(c != 0), 0.5)
        for t in (cl.tx, cl.ty):
            U = perm_matrix(N, t); worst = max(worst, np.abs(H @ U - U @ H).max()/scale)
        check(f'L0 {tag} [H, U_g] for every point operation and both translations, l {lz} h {hz} ({", ".join(info)})', worst, 1e-14)
        if 'R2' in cl.point_ops():
            check(f'L0 {tag} C3^3 = 1', worst3, 1e-14)

def L0_nosym(cl, tag):
    for lz, hz in ((0.2, 0.7324), (-0.37, 0.0), (0.0, 1.6646)):
        H = full_H(cl, lz, hz); eng = E.NoU1LayoutEngine(cl, nosym=True, alpha=ALPHA, hz=hz, lzpm=lz)
        Hb, m, _ = eng.dense(); k = eng.keys[:eng.dim].astype(np.int64)
        assert sorted(k.tolist()) == list(range(1 << cl.N))
        check(f'L0 {tag} trivial-group engine vs dense_H element by element / max |H|, l {lz} h {hz}', float(np.abs(Hb - H[np.ix_(k, k)]).max()/np.abs(H).max()), 1e-14)

def L0_L1b_blocks(cl, tag, ops, real_form):
    N = cl.N; Ttr = np.array(TS)
    for lz, hz in ((0.2, 0.7324), (-0.37, 0.0), (0.25, 4.4388)):
        H = full_H(cl, lz, hz); Ef, Vf = np.linalg.eigh(H); mf = np.array([bin(s).count('1') - 0.5*N for s in range(1 << N)])
        P2 = np.abs(Vf)**2; exact = []
        e0 = Ef.min()
        for Tq in TS:
            f = np.exp(-(Ef - e0)/Tq); exact.append([f.sum(), f @ (mf @ P2), f @ ((mf*mf) @ P2)])
        exact = np.array(exact)
        tot = 0; herm = 0.0; expl = 0.0; nrmw = 0.0; levs = []; blk = np.zeros_like(exact); vec = 0.0; nreal = 0
        for b, eng in engines(cl, ops, real_form, lz, hz):
            tot += b['mult']*eng.levels; nreal += eng.antiunitary
            Hm, m, basis = eng.dense()
            herm = max(herm, float(np.abs(Hm - Hm.conj().T).max()/np.abs(Hm).max()))
            Ev, U = np.linalg.eigh(Hm); levs += list(Ev)*b['mult']; Pb = np.abs(U)**2
            for i, Tq in enumerate(TS):
                f = np.exp(-(Ev - e0)/Tq); blk[i] += b['mult']*np.array([f.sum(), f @ (m @ Pb), f @ ((m*m) @ Pb)])
            th = eng.theta if eng.antiunitary else 0.0
            Vg = np.exp(1j*th*np.array([bin(s).count('1') for s in range(1 << N)]))
            Ae, bas, nw = explicit_block(eng, (Vg[:, None]*H)*np.conj(Vg)[None, :]); nrmw = max(nrmw, nw)
            pos = {x: i for i, x in enumerate(basis)}; ix = [pos[x] for x in bas]
            expl = max(expl, float(np.abs(Hm[np.ix_(ix, ix)] - Ae).max()) if len(ix) else 0.0)
            vec = max(vec, block_vector_checks(f'{tag} block {b["k"]} {b["irrep"]}', eng, 1000003 + 17))
        sfx = f'l {lz} h {hz}'
        check(f'L0 {tag} sum of mult x levels = 2^N ({tot} vs {1 << N}; {nreal} blocks in real form), {sfx}', float(tot != 1 << N), 0.5)
        check(f'L0 {tag} blocks Hermitian (/ max |H_b|), {sfx}', herm, 1e-14)
        check(f'L0 {tag} |b_a|^2 = |G| (normalisation of the rows), {sfx}', nrmw, 1e-12)
        check(f'L0 {tag} block matrices vs <b_c|H\'|b_a> from the group definition, {sfx}', expl, 1e-13)
        check(f'L1b {tag} union of block levels vs full spectrum, {sfx}', float(np.abs(np.sort(levs) - Ef).max()) if len(levs) == len(Ef) else np.inf, 1e-12)
        check(f'L1b {tag} sum over blocks of Tr(e^(-H/T) M^p), p = 0, 1, 2, vs full space (/ max(|exact|, Z (N/2)^p)), {sfx}',
              float(np.max(np.abs(blk - exact)/np.maximum(np.abs(exact), exact[:, :1]*np.array([1.0, N/2, (N/2)**2])))), 1e-12)
        check(f'L1b {tag} per block, per vector: Krylov Z, M, M^2 vs dense of the block, {sfx}', vec, 1e-11)
        th = blk[:, 2]/blk[:, 0] - (blk[:, 1]/blk[:, 0])**2; tx = exact[:, 2]/exact[:, 0] - (exact[:, 1]/exact[:, 0])**2
        check(f'L1b {tag} chi T = <M^2> - <M>^2 from the blocks vs full space, {sfx}', rel(th, tx), 1e-11)

def L1a(cl, tag):
    N = cl.N; worst = 0.0; wth = 0.0
    for lz, hz in ((0.0, 0.0), (0.2, 0.0), (0.0, 1.6646), (0.2, 1.6646)):
        P, S = F.terms(cl, ALPHA, 0.0, lz, hz, 0.0); op = F.Op(N, P, S); eng = E.NoU1LayoutEngine(cl, nosym=True, alpha=ALPHA, hz=hz, lzpm=lz)
        Hd = F.dense_H(N, P, S); Ed, Vd = np.linalg.eigh(Hd); md = np.array([bin(s).count('1') - 0.5*N for s in range(1 << N)])
        for r in range(3):
            A0, B0, e1, e2 = F.lanczos_obs(op, 1000003 + r, NL); ref, _, _, _ = F.obs_record(A0, B0, e1, e2)
            x = eng.start_vector(F.vector_seed(1, r, -1)); A, B, d1, d2 = eng.lanczos_obs(x, NL); rec = E.ftlm_record(A, B, d1, d2, eng.antiunitary)
            rv = np.empty(1 << N, complex); F.lib().zrandn(1 << N, 1000003 + r, rv.ctypes.data); rv /= np.linalg.norm(rv)
            c = Vd.conj().T @ rv; cm1 = Vd.conj().T @ (md*rv); cm2 = Vd.conj().T @ (md*md*rv)
            for Tq in TS:
                e0 = min(Ed.min(), min(ref['theta'])); f = np.exp(-(Ed - e0)/Tq)
                ex = np.array([np.sum(np.abs(c)**2*f), np.sum(np.conj(c)*f*cm1).real, np.sum(np.conj(c)*f*cm2).real])
                a_ = krylov(rec['theta'], rec['w'], rec['aM'], rec['aM2'], Tq, e0); b_ = krylov(ref['theta'], ref['w'], ref['aM'], ref['aM2'], Tq, e0)
                worst = max(worst, rel3(a_, b_, N), rel3(a_, ex, N), rel3(b_, ex, N))
            if len(rec['theta']) == len(ref['theta']):
                wth = max(wth, float(np.max(np.abs(np.array(rec['theta']) - np.array(ref['theta'])))))
    check(f'L1a {tag} trivial-group engine vs full-space run, per vector Z, M, M^2 (and vs dense), 4 (l, h)', worst, 1e-11)
    print(f'info  L1a {tag} largest |theta difference| between the two runs: {wth:.2e}')

def L1c(cl, tag, ops, real_form, nosym=False):
    N = cl.N; fields = (0.0, 0.7324, 4.4388); worst = 0.0; wex = 0.0
    for b, eng in engines(cl, ops, real_form, 0.0, 0.0, nosym):
        seed = 1000003*3 + 5; x = eng.start_vector(seed); sl = eng.lanczos_sliced(x.copy(), NL); recs = E.sliced_records(sl, N, fields)
        for h, rs in zip(fields, recs):
            eng.set_params(1.0, ALPHA, h, 0.0); A, B, d1, d2 = eng.lanczos_obs(eng.start_vector(seed), NL); rd = E.ftlm_record(A, B, d1, d2, eng.antiunitary)
            for Tq in TS:
                e0 = min(min(rs['theta']), min(rd['theta']))
                a_ = krylov(rs['theta'], rs['w'], rs['aM'], rs['aM2'], Tq, e0); b_ = krylov(rd['theta'], rd['w'], rd['aM'], rd['aM2'], Tq, e0)
                worst = max(worst, rel3(a_, b_, N))
            wex = max(wex, block_vector_checks('', eng, seed))
        eng.set_params(1.0, ALPHA, 0.0, 0.0)
    check(f'L1c {tag} lambda = 0: M-sliced run at h = 0 vs direct runs at h = 0, 0.7324, 4.4388 (same vector)', worst, 1e-11)
    check(f'L1c {tag} lambda = 0: direct runs vs dense of the block', wex, 1e-11)

def stratified(cl, tag):
    """start vectors inside one N_up sector: per vector against dense of the block"""
    worst = 0.0; plain = 0.0
    for b, eng in engines(cl, None, True, 0.2, 0.7324)[:3]:
        for n in range(cl.N + 1):
            if eng.levels_n[n] > 0:
                worst = max(worst, block_vector_checks('', eng, 77 + n, n))
                plain = max(plain, block_vector_checks('', eng, 77 + n, n, floor=False))
    print(f'info  L1b {tag} --stratify-m, relative to the vector\'s own Z, M, M^2 only (no Z_b / D_b floor): {plain:.2e}')
    check(f'L1b {tag} start vectors in one N_up sector (--stratify-m): Krylov vs dense of the block (floor Z_b / D_b)', worst, 1e-11)

def driver(cl, tag, vec):
    """nou1_ftlm.py --sym all --dense / FTLM and nou1_post.py against the full-space dense run"""
    T = np.array([0.3, 0.5, 1.0, 2.0, 4.0])
    with tempfile.TemporaryDirectory() as wd:
        run = lambda *x: subprocess.run([sys.executable, os.path.join(ROOT, 'bench', 'ftlm', 'nou1_ftlm.py'), vec, '--alpha', str(ALPHA)] + list(x),
                                        capture_output=True, text=True)
        ref = os.path.join(wd, 'ref.json'); r0 = run('--lzpm', '0.2', '--hz', '0.7324', '--dense', '--out', ref)
        assert r0.returncode == 0, r0.stderr[-3000:]
        r1 = run('--sym', 'all', '--lzpm', '0,0.2', '--hz', '0,0.7324', '--dense', '--out', os.path.join(wd, 'd_h{hz}_l{lzpm}.json'))
        assert r1.returncode == 0, r1.stderr[-3000:]
        r2 = run('--sym', 'all', '--lzpm', '0,0.2', '--hz', '0,0.7324', '--R', '6', '--NL', '80', '--u1-ref', '--out', os.path.join(wd, 'f_h{hz}_l{lzpm}.json'))
        assert r2.returncode == 0, r2.stderr[-3000:]
        recR = json.load(open(ref)); recD = json.load(open(os.path.join(wd, 'd_h0.7324_l0.2.json'))); recF = json.load(open(os.path.join(wd, 'f_h0.7324_l0.2.json')))
        tR, _ = Q.thermo(recR, T); tD, _ = Q.thermo(recD, T); tF, jF = Q.thermo(recF, T)
        check(f'driver {tag} --sym all --dense through nou1_post: lnZ, E, C, S vs the full-space dense run', float(np.abs(tD - tR).max()), 1e-11)
        H = full_H(cl, 0.2, 0.7324); Ef, Vf = np.linalg.eigh(H); mf = np.array([bin(s).count('1') - 0.5*cl.N for s in range(1 << cl.N)])
        P2 = np.abs(Vf)**2; M1, M2 = mf @ P2, (mf*mf) @ P2; mx = []
        for Tq in T:
            f = np.exp(-(Ef - Ef.min())/Tq); z = f.sum(); a1, a2 = (f @ M1)/z, (f @ M2)/z; mx.append([a1/cl.N, a2/cl.N, (a2 - a1*a1)/(cl.N*Tq)])
        mx = np.array(mx).T; mD, _ = Q.magnet(recD, T)
        check(f'driver {tag} --sym all --dense through nou1_post: M, M^2, chi vs full space', float(np.abs(mD - mx).max()), 1e-11)
        mF, jM = Q.magnet(recF, T); R = len(jF)
        sig = np.sqrt((R - 1)/R*((jF - jF.mean(0))**2).sum(0)); sm = np.sqrt((R - 1)/R*((jM - jM.mean(0))**2).sum(0))
        z = max(float(np.max(np.abs(tF - tR)[2:]/np.maximum(sig[2:], 1e-12))), float(np.max(np.abs(mF - mx)/np.maximum(sm, 1e-12))))
        print(f'info  driver {tag} FTLM R 6 (blocks) vs exact: largest |difference| / jackknife sigma over C, S, M, M^2, chi: {z:.2f}')
        check(f'driver {tag} FTLM (R 6 per block) C, S, M, chi within 5 jackknife sigma of exact (statistical)', z, 5.0)
        r3 = run('--sym', 'all', '--hz', '0.7324', '--lzpm', '0', '--R', '2', '--NL', '60', '--blocks', '0,1', '--blocks-out', os.path.join(wd, 'p.jsonl'),
                 '--out', os.path.join(wd, 'p.json'))
        assert r3.returncode == 0, r3.stderr[-3000:]
        n1 = sum(1 for _ in open(os.path.join(wd, 'p.jsonl')))
        r4 = run('--sym', 'all', '--hz', '0.7324', '--lzpm', '0', '--R', '2', '--NL', '60', '--blocks', '0,1', '--blocks-out', os.path.join(wd, 'p.jsonl'),
                 '--out', os.path.join(wd, 'p2.json'))
        assert r4.returncode == 0, r4.stderr[-3000:]
        same = json.load(open(os.path.join(wd, 'p.json')))['vectors_data'] == json.load(open(os.path.join(wd, 'p2.json')))['vectors_data']
        check(f'driver {tag} --blocks-out resume: nothing rerun, same vectors', float(not (same and n1 == 2 and sum(1 for _ in open(os.path.join(wd, 'p.jsonl'))) == 2)), 0.5)

t0 = time.perf_counter()
tri9 = L.LatticeCluster('triangular', (3, 0), (0, 3)); tri12 = L.LatticeCluster('triangular', (2, 2), (-2, 4))
print(f'point operations: tri9 {tri9.point_ops()}, tri12 {tri12.point_ops()}')
for cl, tag in ((tri9, 'tri9'), (tri12, 'tri12')):
    L0_group(cl, tag); L0_nosym(cl, tag)
for cl, tag in ((tri9, 'tri9'), (tri12, 'tri12')):
    L0_L1b_blocks(cl, tag + ' full group', None, True)
L0_L1b_blocks(tri12, 'tri12 full group, no real form', None, False)
L0_L1b_blocks(tri12, 'tri12 T x I only (no C3, no Theta)', ('E', 'R3'), False)
L0_L1b_blocks(tri12, 'tri12 T x I with mirrors (real form, no C3)', ('E', 'R3', 'S0', 'S3'), True)
L0_L1b_blocks(tri9, 'tri9 T x C3 (no mirrors)', ('E', 'R2', 'R4'), True)
for cl, tag in ((tri9, 'tri9'), (tri12, 'tri12')):
    L1a(cl, tag)
L1c(tri9, 'tri9 full group', None, True); L1c(tri12, 'tri12 full group', None, True); L1c(tri12, 'tri12 trivial group', None, False, nosym=True)
L1c(tri12, 'tri12 T x I', ('E', 'R3'), False)
stratified(tri12, 'tri12')
driver(tri12, 'tri12', '2,2,-2,4'); driver(tri9, 'tri9', '3,0,0,3')
print(f'{NCHK[0] - len(FAILS)}/{NCHK[0]} passed, {time.perf_counter() - t0:.0f} s')
if FAILS:
    print('failed:', *FAILS, sep='\n  ')
    sys.exit(1)
