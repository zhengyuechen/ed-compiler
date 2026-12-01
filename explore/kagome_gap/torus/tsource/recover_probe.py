#!/usr/bin/env python3
"""Recover the archived purified-mixture ten-site optimum; run only on the cluster."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import numpy as np
from gapcert.local import (EngineH, _FuncOp, _wb, popcount, exchange, site_op,
                           total_spin, Z1, SP1, lanczos_vector, torus_level)
from edc_triplet_source import load_rule, region_positions, measure, ARCHIVED

# copied from gapcert/local.py at 5775561, only additional return values
# The matrix-free branch's Schmidt construction, products, penalties, cutoff
# and seed-5 solver calls are unchanged. Extra outputs retain u,w,pr,X,
# repeat the triplet solve at seed 11, and measure the second eigenvalue by
# deflation; the unused dense branch is omitted.
def region_bound_sector(eh, nup, V, E0, bonds, A, device='cpu', matrix_free=None, seeds=(5, 11)):
    """region_bound without leaving the S_z sectors (same quantity, same purification for a degenerate level).
    The level is given as sector vectors V (columns) of eh's sector nup.  Per S_z of the region A: the block
    M_p[a, (b, alpha)] of the purified state, its Schmidt vectors chi on B in the one sector of B that carries
    weight (engines of B only for those sectors), B operators applied there (H_B by the engine, sigma^z, sigma^+
    through the sorted basis lists); the final matrices are built only on total S_z = 0 (and S_z = 1 for S^+):
    at most C(2k, k) rows for a region of k sites."""
    from math import comb
    xp = np
    if device == 'gpu':
        import cupy as xp
    N = eh.n; A = list(A); k = len(A); B = [x for x in range(N) if x not in A]; nB = len(B); dA = 1 << k; bonds = _wb(bonds)
    V = xp.asarray(V); V = V.reshape(V.shape[0], -1); da = V.shape[1]; s = xp.asarray(eh.st[nup])
    acode = xp.zeros(len(s), dtype=xp.int64); bcode = xp.zeros(len(s), dtype=xp.int64)
    for t_, i in enumerate(A): acode |= ((s >> i) & 1) << (k - 1 - t_)           # first site of A = high bit (site_op convention)
    for u, i in enumerate(B): bcode |= ((s >> i) & 1) << u                       # B engine convention: bit u = site u of B
    del s
    pa = popcount(k); rankA = np.zeros(dA, dtype=np.int64); codes = {}
    for p in range(k + 1):
        c = np.nonzero(pa == p)[0]; rankA[c] = np.arange(len(c)); codes[p] = c
    pa_x = xp.asarray(pa)[acode]; ra_x = xp.asarray(rankA)[acode]; del acode
    posB = {x: c for c, x in enumerate(B)}; ehB = EngineH(nB, [(posB[i], posB[j], w) for i, j, w in bonds if i in posB and j in posB], device)
    chi, rp, stB = {}, {}, {}
    schmidt_u, schmidt_w = [], []  # additional return values only
    for p in range(k + 1):
        m = nup - p
        if not 0 <= m <= nB: continue
        sel = xp.nonzero(pa_x == p)[0]
        if len(sel) == 0: continue
        ehB.sector(m); sb = xp.asarray(ehB.st[m]); bi = ehB.index(m, bcode[sel], xp)                      # Lin tables of the B sector
        Mx = xp.zeros((comb(k, p), len(sb)*da))
        for al in range(da): Mx[ra_x[sel], bi*da + al] = V[sel, al]/np.sqrt(da)
        rho = Mx @ Mx.T; rho = rho.get() if hasattr(rho, 'get') else rho; w, u = np.linalg.eigh(rho); keep = w > 1e-13
        if keep.any():
            full_u = np.zeros((dA, int(keep.sum()))); full_u[codes[p]] = u[:, keep]
            schmidt_u.append(full_u); schmidt_w.append(w[keep])
            chi[p] = (Mx.T @ xp.asarray(u[:, keep]))/xp.asarray(np.sqrt(w[keep])); rp[p] = int(keep.sum()); stB[p] = sb
        del Mx, sel, bi
    del pa_x, ra_x, bcode
    ps = sorted(chi); off = {}; rk = 0
    for p in ps:
        off[p] = rk; rk += rp[p]
    pr = np.concatenate([[p]*rp[p] for p in ps])                                  # A-side up count of every Schmidt vector
    host = lambda X: X.get() if hasattr(X, 'get') else X
    cols = lambda X, p: X.reshape(len(stB[p]), da*rp[p])                          # rows b, columns (alpha, r)
    hB = np.zeros((rk, rk))
    for p in ps:                                                                  # H_B through the engine of that sector
        opB = ehB.op(nup - p); X = cols(chi[p], p); Y = xp.empty_like(X); y = xp.empty(X.shape[0])
        for c in range(X.shape[1]):
            opB.matvec(xp.ascontiguousarray(X[:, c]), y); Y[:, c] = y
        hB[off[p]:off[p] + rp[p], off[p]:off[p] + rp[p]] = host(chi[p].T @ Y.reshape(-1, rp[p])); del X, Y

    def zmat(u):                                                                  # <chi|sigma^z_u|chi>
        Z = np.zeros((rk, rk))
        for p in ps:
            zz = (2*((stB[p] >> u) & 1) - 1).astype(xp.float64); X = cols(chi[p], p)*zz[:, None]
            Z[off[p]:off[p] + rp[p], off[p]:off[p] + rp[p]] = host(chi[p].T @ X.reshape(-1, rp[p]))
        return Z

    def pmat(u):                                                                  # <chi|sigma^+_u|chi>: B sector m -> m + 1, i.e. p -> p - 1
        Pm = np.zeros((rk, rk))
        for p in ps:
            if p - 1 not in chi: continue
            src = xp.nonzero(((stB[p] >> u) & 1) == 0)[0]; tgt = stB[p][src] | (1 << u); pos = ehB.index(nup - (p - 1), tgt, xp)
            X = cols(chi[p], p); Y = xp.zeros((len(stB[p - 1]), X.shape[1])); Y[pos] = X[src]
            Pm[off[p - 1]:off[p - 1] + rp[p - 1], off[p]:off[p] + rp[p]] = host(chi[p - 1].T @ Y.reshape(-1, rp[p])); del X, Y
        return Pm
    crossing = [((i, j) if i in A else (j, i)) + (w,) for i, j, w in bonds if (i in A) != (j in A)]
    Zb = {j: zmat(posB[j]) for j in sorted({j for _, j, _ in crossing})}; Pb = {j: pmat(posB[j]) for j in B}
    SpB = sum(Pb.values())
    posA = {x: c for c, x in enumerate(A)}
    HA = sum(w*(0.5*exchange(k, posA[i], posA[j]) - 0.25*np.eye(dA)) for i, j, w in bonds if i in posA and j in posA) if k > 1 else np.zeros((2, 2))
    if matrix_free is None: matrix_free = k >= 8
    if matrix_free:
        result = _region_matrix_free(HA, hB, Zb, Pb, SpB, crossing, posA, k, pr, rk, E0, A, nup, ps, device, seeds)
        result['u'] = np.concatenate(schmidt_u, axis=1)
        result['w'] = np.concatenate(schmidt_w)
        result['pr'] = pr
        return result
    raise ValueError('recovery uses the archived matrix-free branch only')

def _region_matrix_free(HA, hB, Zb, Pb, SpB, crossing, posA, k, pr, rk, E0, A, nup, ps, device, seeds=(5, 11)):
    """The same bound as the dense path of region_bound_sector, for large regions: the space H_A (x) span(chi) as
    coefficient matrices X (2^k x rank), (O_A (x) O_B) X = O_A X O_B^T, a handful of small matrix products per
    application.  Lowest S = 1 energy: lowest eigenvalue of H + c [(S^2 - 2)^2 + (S_z - 1)^2] (exact: H and S^2 commute
    on this space, every other spin is pushed up by at least 4c = 8 J, above every S = 1 energy of interest, since
    the space lies above E0); singlet check with c [(S^2)^2 + S_z^2]."""
    xp = np
    if device == 'gpu':
        import cupy as xp
    dA = 1 << k; pa = popcount(k); c = 2.0                              # every state here is above E0: a shift of 4c = 8 J clears the S = 1 energies (< E0 + 1.2)
    T = lambda M: xp.asarray(np.ascontiguousarray(M, dtype=np.float64))
    HAx, hBx = T(HA), T(hB); SpAx = T(total_spin(k)[0]); SpBx = T(SpB)
    terms = []
    for i, j, w in crossing:
        t_ = posA[i]; terms.append((0.25*w, T(site_op(k, t_, Z1)), T(Zb[j]), T(site_op(k, t_, SP1)), T(Pb[j])))
    szA = xp.asarray(pa - k/2.0); szB = xp.asarray(-(np.asarray(pr) - k/2.0)); Sz = szA[:, None] + szB[None, :]      # total S_z of |a>|chi_r>

    def Hx(X):
        Y = HAx @ X + X @ hBx.T
        for w, zA, Zj, spA, Pj in terms:
            Y += w*(zA @ X @ Zj.T + 2*spA @ X @ Pj + 2*spA.T @ X @ Pj.T)       # sigma^+_i sigma^-_j: Pj^T on B -> X (Pj^T)^T
        return Y

    def Spx(X):
        return SpAx @ X + X @ SpBx.T

    def S2x(X):                                                                  # S^2 = S^- S^+ + S_z^2 + S_z
        U = Spx(X); return SpAx.T @ U + U @ SpBx + (Sz*Sz + Sz)*X

    def lowest(target_sz, spin, starts):
        def mv(x):                                                               # H + c [(S^2 - s(s+1))^2 + (S_z - m)^2]: both terms >= 0, zero only on spin s
            X = x.reshape(dA, rk); D = S2x(X) - spin*(spin + 1)*X
            return (Hx(X) + c*(S2x(D) - spin*(spin + 1)*D) + c*((Sz - target_sz)**2)*X).ravel()
        op = _FuncOp(xp, dA*rk, mv)
        runs = []
        for seed in starts:
            v, lam, res, it = lanczos_vector(op, seed=seed)  # same operator and Schmidt data for every start
            X = v.reshape(dA, rk)
            energy = float(xp.sum(X*Hx(X)))
            runs.append(dict(seed=seed, energy=energy, bound=energy-E0,
                             S2=float(xp.sum(X*S2x(X))), Sz=float(xp.sum(X*Sz*X)),
                             penalised_energy=lam, residual=res, steps=it,
                             X=(X.get() if hasattr(X, 'get') else X.copy())))
        return runs, op
    triplets, op1 = lowest(1.0, 1, seeds)
    singlets, _ = lowest(0.0, 0, (5,))
    first, singlet = triplets[0], singlets[0]
    # Additional diagnostic return: deflate the optimum of the SAME penalised problem.
    v1 = T(first['X']).ravel()
    def mv_next(v):
        return op1.f(v) + 100.0*xp.dot(v1, v)*v1
    vn, En, rn, itn = lanczos_vector(_FuncOp(xp, dA*rk, mv_next), seed=5)
    Xn = vn.reshape(dA, rk)
    next_s2 = float(xp.sum(Xn*S2x(Xn))); next_sz = float(xp.sum(Xn*Sz*Xn))
    next_energy = float(xp.sum(Xn*Hx(Xn)))
    return dict(sites=[int(x) for x in A], schmidt_rank=rk, bound=first['bound'],
                singlet_check=singlet['bound'], singlet_S2=singlet['S2'], singlet_Sz=singlet['Sz'],
                space=dA*rk, matrix_free=True,
                B_sectors_built=sorted(nup - p for p in ps), S2_check=[singlet['S2'], first['S2']],
                seed_runs=triplets, residual=first['residual'],
                second_bound=next_energy-E0, second_penalised_energy=En, separation=next_energy-first['energy'],
                second_S2=next_s2, second_Sz=next_sz, second_residual=rn, second_steps=itn)



def main():
    options = dict(a.split('=', 1) for a in sys.argv[1:])
    out = Path(options.get('out', 'recover30.json'))
    rules = Path(options.get('rules', 'recovered_rules'))
    rules.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    vec = ((2, 1), (-2, 4)); sites = [0, 2, 3, 1, 28, 29, 27, 6, 5, 26]
    archived_E, archived_gap = ARCHIVED[(2, 1, -2, 4)]
    bound = .3607978407324932
    checks, diagnostics = [], []
    result = dict(status='recovering', archived_E0=archived_E, archived_gap=archived_gap,
                  archived_bound=bound, checks=checks, diagnostics=diagnostics)

    def json_safe(value):
        # Undefined ratios/nonfinite findings are recorded as null, never a gate.
        if isinstance(value, dict):
            return {k: json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def save():
        out.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False)+'\n')

    def finding(name, value, tolerance=None):
        finite = value is not None and bool(np.isfinite(value))
        return dict(name=name, value=float(value) if finite else None,
                    tolerance=tolerance, passed=bool(finite and (tolerance is None or abs(value) <= tolerance)),
                    criterion='finite' if tolerance is None else 'absolute value <= tolerance')

    def check(name, value, tolerance):
        entry = finding(name, value, tolerance)
        checks.append(entry)
        save()  # include the failing check before aborting
        assert entry['passed'], entry

    def diagnostic(name, value, tolerance=None):
        entry = finding(name, value, tolerance)
        diagnostics.append(entry)
        return entry

    def relative(numerator, denominator):
        return float(numerator/denominator) if denominator > 0 else None

    save()
    print('recover: torus_level GPU, archived purified two-fold singlet', flush=True)
    TL = torus_level(vec, 'gpu')
    result.update(E0=TL['E0'], gap=TL['gap'], singlet_degeneracy=int(TL['V'].shape[1]))
    check('archived E0', TL['E0']-archived_E, 1e-9)
    check('archived gap', TL['gap']-archived_gap, 1e-9)
    check('singlet degeneracy 2', TL['V'].shape[1]-2, 0)
    print('recover: matrix-free regional optimisation, seeds 5 and 11', flush=True)
    recovered = region_bound_sector(TL['eh'], TL['nup'], TL['V'], TL['E0'], TL['t']['bonds'], sites,
                                    device='gpu', matrix_free=True, seeds=(5, 11))
    u, w, pr = (recovered.pop(k) for k in ('u', 'w', 'pr'))
    runs = recovered['seed_runs']
    raw_X = [run.pop('X') for run in runs]
    result.update(recovered)
    check('archived regional bound', result['bound']-bound, 1e-8)
    check('archived Schmidt rank 1024', result['schmidt_rank']-1024, 0)
    check('u orthonormal', np.linalg.norm(u.T @ u-np.eye(len(w))), 1e-8)
    for key, target, tolerance in (('singlet_S2', 0, 1e-6), ('singlet_Sz', 0, 1e-6),
                                   ('second_S2', 2, 1e-8), ('second_Sz', 1, 1e-8)):
        diagnostic(key, result[key]-target, tolerance)
    result['optimum_uniqueness'] = dict(separation=result['separation'],
        resolved_at_1e_minus_8=bool(result['separation'] > 1e-8),
        note='separation is informative only if the second-state spin diagnostics pass; it does not establish coefficient reproducibility')
    overlap = float(np.sum(raw_X[0]*raw_X[1]))
    sign11 = -1 if overlap < 0 else 1
    raw_X[1] *= sign11
    result['reproducibility'] = dict(seed5_bound=runs[0]['bound'], seed11_bound=runs[1]['bound'],
        bound_difference=runs[1]['bound']-runs[0]['bound'], seed11_sign=sign11,
        unprojected_X_overlap_before_sign_alignment=overlap,
        relative_unprojected_X_difference=relative(np.linalg.norm(raw_X[0]-raw_X[1]), np.linalg.norm(raw_X[0])))
    pc = popcount(len(sites))
    allowed_X = pc[:, None] == pr[None, :] + 1
    allowed_O = pc[:, None]-pc[None, :] == 1
    Sp, _, Z = total_spin(len(sites)); Sz = Z/2.
    positions = region_positions(TL['t'], sites)
    operators, projected_X, direction_images = [], [], []
    rule = None
    for run, Xraw in zip(runs, raw_X):
        seed = run['seed']
        prefix = f'seed {seed}: '
        # Diagnose the amplified leakage using the unprojected X only.
        Oraw = (Xraw/np.sqrt(w)[None, :]) @ u.T
        leakage = relative(np.linalg.norm(Oraw[~allowed_O]), np.linalg.norm(Oraw))
        diagnostic(prefix+'relative forbidden-dSz Frobenius norm before cleanup', leakage, 1e-8)
        del Oraw
        removed = relative(np.linalg.norm(Xraw[~allowed_X]), np.linalg.norm(Xraw))
        run['projection'] = dict(removed_relative_frobenius_norm=removed,
                                 lanczos_residual=run['residual'],
                                 note='X is projected before inverse Schmidt weights; removed norm is expected near the Lanczos residual')
        diagnostic(prefix+'removed relative X Frobenius norm', removed)
        diagnostic(prefix+'S2 - 2 (unprojected X)', run['S2']-2, 1e-6)
        diagnostic(prefix+'Sz - 1 (unprojected X)', run['Sz']-1, 1e-6)
        X = Xraw.copy()
        X[~allowed_X] = 0.
        O = (X/np.sqrt(w)[None, :]) @ u.T
        # u has exact up-count support: O has exact dSz=1 without O cleanup.
        frob = float(np.linalg.norm(O))
        diagnostic(prefix+'relative [Sz_A,O]-O', relative(np.linalg.norm(Sz @ O-O @ Sz-O), frob), 1e-8)
        diagnostic(prefix+'relative [Sp_A,O]', relative(np.linalg.norm(Sp @ O-O @ Sp), frob), 1e-8)
        check(prefix+'operator reconstructs projected X', np.linalg.norm((O @ u)*np.sqrt(w)[None, :]-X), 1e-8)
        singular = np.linalg.svd(O, compute_uv=False)
        Ou = O @ u
        directions = np.sum(np.abs(Ou)**2, axis=0)
        conditioning = dict(w_min=float(w.min()), w_max=float(w.max()),
            schmidt_weight_condition_number=float(w.max()/w.min()),
            max_inverse_sqrt_weight=float(1/np.sqrt(w.min())),
            singular_largest=float(singular[0]), singular_smallest=float(singular[-1]),
            spectral_norm=float(singular[0]), frobenius_norm=frob,
            schmidt_direction_frobenius_fractions={str(cut): relative(directions[w < cut].sum(), frob**2)
                                                 for cut in (1e-6, 1e-8, 1e-10)},
            rank=len(w), dimension=1 << len(sites),
            domain='all of H_A' if len(w) == 1 << len(sites) else 'span(u) only; zero on its orthogonal complement')
        # No conditioning magnitude is a rejection criterion. These pass flags
        # mean finite/defined only; commutators above retain the old tolerances.
        conditioning_checks = [finding(key, value) for key, value in conditioning.items()
                               if isinstance(value, (int, float))]
        conditioning_checks.extend(finding('fraction w < '+cut, value)
                                   for cut, value in conditioning['schmidt_direction_frobenius_fractions'].items())
        run.update(conditioning=conditioning, conditioning_checks=conditioning_checks)
        name = 'probe30_hex10' if seed == 5 else f'probe30_hex10_seed{seed}'
        arrayfile = rules/(name+'.npz'); rulefile = rules/(name+'.json')
        np.savez(arrayfile, O=O, u=u, w=w, pr=pr, X=X, X_unprojected=Xraw, singular_values=singular)
        ruledata = dict(name=name, positions=positions,
                        operator=dict(dense=arrayfile.name, key='O'), placements='one')
        rulefile.write_text(json.dumps(ruledata, indent=2)+'\n')
        loaded_rule = load_rule(rulefile)
        run['rule'] = dict(path=str(rulefile), sha256=loaded_rule.sha256, positions=positions,
                           placements='one', archived_sites=sites)
        run['arrays'] = dict(path=str(arrayfile), keys=['O', 'u', 'w', 'pr', 'X', 'X_unprojected', 'singular_values'])
        run['validation'] = ('public measure regression below' if seed == 5 else
                             'restricted bound only; reproduced by construction; no public measure regression')
        if seed == 5:
            rule = loaded_rule
            result.update(conditioning=conditioning, rule=run['rule'], arrays=run['arrays'])
        operators.append(O); projected_X.append(X); direction_images.append(Ou)
        save()
    delta_X = projected_X[0]-projected_X[1]
    delta_O = operators[0]-operators[1]
    result['reproducibility'].update(
        relative_X_difference=relative(np.linalg.norm(delta_X), np.linalg.norm(projected_X[0])),
        relative_O_difference=relative(np.linalg.norm(delta_O), np.linalg.norm(operators[0])),
        X_comparison='projected X, sign aligned; unprojected difference also recorded above')
    band_specs = [('w >= 1e-6', w >= 1e-6),
                  ('1e-8 <= w < 1e-6', (w >= 1e-8) & (w < 1e-6)),
                  ('1e-10 <= w < 1e-8', (w >= 1e-10) & (w < 1e-8)),
                  ('w < 1e-10', w < 1e-10)]
    bands = []
    delta_Ou = delta_O @ u
    for label, mask in band_specs:
        strength5 = float(np.linalg.norm(direction_images[0][:, mask])**2)
        strength11 = float(np.linalg.norm(direction_images[1][:, mask])**2)
        difference = relative(np.linalg.norm(delta_Ou[:, mask]), np.sqrt(strength5))
        band = dict(band=label, directions=int(mask.sum()),
                    seed5_frobenius_share=relative(strength5, np.linalg.norm(operators[0])**2),
                    seed11_frobenius_share=relative(strength11, np.linalg.norm(operators[1])**2),
                    relative_difference=difference)
        band['checks'] = [finding(key, band[key]) for key in
                          ('directions', 'seed5_frobenius_share', 'seed11_frobenius_share', 'relative_difference')]
        bands.append(band)
    result['reproducibility']['schmidt_weight_bands'] = bands
    result['status'] = 'recovered; regression pending'
    save()
    # Release the original ED state before public measure builds a fresh one.
    del TL, raw_X, Xraw, operators, projected_X, direction_images, delta_X, delta_O, delta_Ou
    del O, X, u, w, pr, singular, directions, Ou, loaded_rule
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()
    print('recover: seed-5 regression through public measure (fresh ED singlet and triplet)', flush=True)
    regression = measure(*vec, rule, device='gpu')
    result['regression'] = regression
    result['row'] = regression['row']
    save()
    check('regression R_mix', regression['R']['mixture']-bound, 1e-8)
    result['status'] = 'complete'
    save()
    print('Restricted bounds:', {run['seed']: run['bound'] for run in runs},
          'difference (11-5):', result['reproducibility']['bound_difference'], flush=True)
    print('Second restricted state:', result['second_bound'], 'separation:', result['separation'],
          'S2:', result['second_S2'], 'Sz:', result['second_Sz'], flush=True)
    for run in runs:
        cond = run['conditioning']
        print(f"seed {run['seed']}: S2={run['S2']:.12g}, Sz={run['Sz']:.12g}, "
              f"w=[{cond['w_min']:.6g}, {cond['w_max']:.6g}], |O|_2={cond['spectral_norm']:.12g}", flush=True)
    print('Schmidt band | directions | seed-5 |O|_F^2 share | seed-11 share | relative coefficient difference', flush=True)
    for band in bands:
        print(band['band'], band['directions'], band['seed5_frobenius_share'],
              band['seed11_frobenius_share'], band['relative_difference'], sep=' | ', flush=True)
    print('Relative X difference:', result['reproducibility']['relative_X_difference'],
          'relative O difference:', result['reproducibility']['relative_O_difference'], flush=True)
    for run in runs:
        print(f"seed {run['seed']} rule sha256: {run['rule']['sha256']}", flush=True)
    print('R per-state:', regression['R']['per_state'], 'range:', regression['R']['range'], flush=True)
    print('Regression row:', json.dumps(result['row']), flush=True)


if __name__ == '__main__':
    main()
