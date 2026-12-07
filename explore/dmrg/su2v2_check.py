#!/usr/bin/env python3
"""Acceptance checks of su2_gpu_v2.patch (SU2GPU2: moves on the device) on the 18-spin YC6 cylinder (2 rings + tail),
against SU2GPU1 (host moves) of the same patched file, from identical copies of one state.

    su2v2_check.py CODE_DIR            CODE_DIR: the patched copy (explore/dmrg/su2_gpu.py inside it)

For S = 0 (K = 0) and S = 1 (K = 1):
  1. a state after two sweeps of SU2GPU1 (D = 64, expansion 1e-2, no noise); SU2GPU2 gets a deep copy of it;
  2. solve(0) on both: energies, and the solved vector of SU2GPU2 (kept on the device) against SU2GPU1's tensor;
  3. right moves r = 0 .. n-2 without expansion (deterministic): multiplet counts, discarded weight, and the energy of the
     state after the move from the host heff at r + 1 (the move must not change the state when nothing is cut);
  4. the same with expansion 1e-2 and room for every direction: energy unchanged by the move, new left tensor isometric
     (stacked blocks per right label have orthonormal columns), for SU2GPU2 and SU2GPU1;
  5. left moves r = n-1 .. 1 likewise (right isometry: orthonormal rows);
  6. reading the state after solve: SU2GPU2 keeps the solved vector on the device until the next move or the end of the
     sweep; after a whole sweep the host tensor at 0 must give the returned energy (host heff), and a deterministic sweep
     (no expansion, no noise) of both engines from identical copies must give the same energy and multiplet counts."""
import sys, os, copy, time, json
CODE = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(CODE, 'explore', 'dmrg')); sys.path.insert(0, CODE)
import numpy as np
import cupy as cp
import su2_gpu as sg
import su2_dmrg as sd
import edc.dmrg.layer as ed


def host_energy(eng, r):
    C = eng.T[r]; HC = eng.heff(r, C); num = sum(float(np.vdot(C[k], HC[k])) for k in C if k in HC); den = sum(float(np.vdot(x, x)) for x in C.values())
    return num/den


def left_iso(eng, r):
    """max |A^T A - 1| over right labels of the left-canonical tensor at r (blocks stacked by (left label, sector))."""
    worst = 0.0
    for lb in eng.labels[r+1]:
        D = eng.D[r+1][lb]
        if not D:
            continue
        rows = [eng.T[r][(la, q, lb)].reshape(-1, D) for la, q in eng._rows(r, lb) if (la, q, lb) in eng.T[r]]
        A = np.concatenate(rows, axis=0); worst = max(worst, float(np.abs(A.T @ A - np.eye(D)).max()))
    return worst


def right_iso(eng, r):
    worst = 0.0
    for la in eng.labels[r]:
        D = eng.D[r][la]
        if not D:
            continue
        cols = [eng.T[r][(la, q, lb)].reshape(D, -1) for q, lb in eng._cols(r, la) if (la, q, lb) in eng.T[r]]
        B = np.concatenate(cols, axis=1); worst = max(worst, float(np.abs(B @ B.T - np.eye(D)).max()))
    return worst


def as_v2(e1):
    e2 = copy.deepcopy(e1); e2.__class__ = sg.SU2GPU2; e2._dev = None; e2.blocks_dev = 0; e2.blocks_host = 0
    e2._Xtgt = [[sg._bytgt(X) for _, _, X, _ in terms] for terms in e2.m.terms]; e2._Ytgt = [[sg._bytgt(Y) for _, _, _, Y in terms] for terms in e2.m.terms]
    return e2


lat = ed.kagome_cylinder(2, 3, tail=True); model = sd.SU2Model(lat); out = dict(lattice=lat.name, N=lat.N, cases=[]); bad = []
if os.environ.get('FORCE_DEV') == '1':                                   # every block through the device Cholesky-QR2 path (no size thresholds)
    sg.SU2GPU2.min_cols = 1; sg.SU2GPU2.min_ratio = 1; out['force_device_factorisation'] = True
    print('FORCE_DEV: every block factorised on the device (min_cols = min_ratio = 1)', flush=True)
print(f'{lat.name}: N = {lat.N}', flush=True)
for S2, K in ((0, 0), (2, 1)):
    t0 = time.perf_counter(); e1 = sg.SU2GPU1(model, S2, K, seed=3)
    for _ in range(2):
        e1.sweep(64, 1e-2, 1e-8, 0.0)
    row = dict(S=S2/2, K=K, D=max(e1.bond_multiplets())); n = e1.n
    # 2. solve
    base = copy.deepcopy(e1); e2 = as_v2(base); E1 = e1.solve(0, 1e-10); E2 = e2.solve(0, 1e-10)
    x1 = e2._dev[1].lay.to_M(e1, e1.T[0]); x2 = cp.asnumpy(e2._dev[2]); sgn = np.sign(float(x1 @ x2)) or 1.0
    row['solve'] = dict(E_v1=E1, E_v2=E2, dE=abs(E1 - E2), vector_diff=float(np.abs(x1 - sgn*x2).max()))
    print(f'S = {S2/2:g}, K = {K}, D = {row["D"]}: solve(0) v1 {E1:.12f}, v2 {E2:.12f}, |dE| {abs(E1-E2):.1e}, vector difference {row["solve"]["vector_diff"]:.1e}', flush=True)
    # 3.-4. right moves, without and with expansion (room for everything: Dmax far above)
    for alpha, label in ((0.0, 'right moves, no expansion'), (1e-2, 'right moves, expansion 1e-2')):
        a1 = copy.deepcopy(base); a2 = as_v2(copy.deepcopy(base)); recs = []
        for r in range(n - 1):
            for eng in (a1, a2):
                Eb = eng.solve(r, 1e-10); eng.move_right(r, 10**6, alpha); Ea = host_energy(eng, r + 1)
                recs.append((r, type(eng).__name__, Eb, Ea, abs(Ea - Eb), left_iso(eng, r), dict(eng.D[r+1])))
        d_en = max(x[4] for x in recs); iso = max(x[5] for x in recs)
        same_D = all(recs[2*i][6] == recs[2*i+1][6] for i in range(n - 1)) if alpha == 0 else None
        row[label] = dict(largest_energy_change=d_en, largest_isometry_error=iso, same_multiplets_v1_v2=same_D,
                          multiplets_v1=[sum(x[6].values()) for x in recs[0::2]], multiplets_v2=[sum(x[6].values()) for x in recs[1::2]])
        print(f'   {label}: largest |E(after move) - E(solve)| {d_en:.1e}, largest |A^T A - 1| {iso:.1e}' + (f', multiplets v1 = v2: {same_D}' if same_D is not None else '')
              + f'; multiplets v1 {row[label]["multiplets_v1"]}, v2 {row[label]["multiplets_v2"]}', flush=True)
        if d_en > 1e-9 or iso > 1e-10 or same_D is False:
            bad.append((S2, K, label))
        # 5. left moves from the right end
        recs = []
        for r in range(n - 1, 0, -1):
            for eng in (a1, a2):
                Eb = eng.solve(r, 1e-10); eng.move_left(r, 10**6, alpha); Ea = host_energy(eng, r - 1)
                recs.append((r, type(eng).__name__, Eb, Ea, abs(Ea - Eb), right_iso(eng, r), dict(eng.D[r])))
        d_en = max(x[4] for x in recs); iso = max(x[5] for x in recs)
        same_D = all(recs[2*i][6] == recs[2*i+1][6] for i in range(n - 1)) if alpha == 0 else None
        lab2 = label.replace('right', 'left'); row[lab2] = dict(largest_energy_change=d_en, largest_isometry_error=iso, same_multiplets_v1_v2=same_D)
        print(f'   {lab2}: largest |E(after move) - E(solve)| {d_en:.1e}, largest |B B^T - 1| {iso:.1e}' + (f', multiplets v1 = v2: {same_D}' if same_D is not None else ''), flush=True)
        if d_en > 1e-9 or iso > 1e-10 or same_D is False:
            bad.append((S2, K, lab2))
    # 6. reading the state after solve; deterministic sweeps from identical copies
    a2 = as_v2(copy.deepcopy(base))
    for r in range(3):                                                 # centre to layer 3 first (the copy has it at 0)
        a2.solve(r, 1e-10); a2.move_right(r, 64, 0.0)
    a2.solve(3, 1e-10)
    stale = float(np.abs(a2._dev[1].lay.to_M(a2, a2.T[3]) - cp.asnumpy(a2._dev[2])).max())
    a1 = copy.deepcopy(base); a2 = as_v2(copy.deepcopy(base))
    Es1 = a1.sweep(64, 0.0, 1e-10, 0.0); Es2 = a2.sweep(64, 0.0, 1e-10, 0.0); Eh2 = host_energy(a2, 0); Eh1 = host_energy(a1, 0)
    row['sweep'] = dict(E_v1=Es1, E_v2=Es2, dE=abs(Es1 - Es2), host_energy_v2=Eh2, host_minus_returned_v2=abs(Eh2 - Es2), host_minus_returned_v1=abs(Eh1 - Es1),
                        same_multiplets=a1.bond_multiplets() == a2.bond_multiplets(), solved_vector_vs_host_tensor_before_move=stale,
                        device_factorised_blocks=a2.blocks_dev, host_factorised_blocks=a2.blocks_host)
    print(f'   deterministic sweep: v1 {Es1:.12f}, v2 {Es2:.12f}, |dE| {abs(Es1-Es2):.1e}; host energy of T[0] after the v2 sweep {Eh2:.12f} '
          f'(|host - returned| v2 {abs(Eh2-Es2):.1e}, v1 {abs(Eh1-Es1):.1e}); multiplets equal: {row["sweep"]["same_multiplets"]}; '
          f'v2 blocks factorised on the device / host: {a2.blocks_dev} / {a2.blocks_host}', flush=True)
    print(f'   after solve(3) without a move, the host tensor T[3] of v2 differs from the solved vector by {stale:.1e} (by design: the vector is written at the next move)', flush=True)
    if abs(Es1 - Es2) > 1e-9 or abs(Eh2 - Es2) > 1e-9 or not row['sweep']['same_multiplets']:
        bad.append((S2, K, 'sweep'))
    row['seconds'] = time.perf_counter() - t0; out['cases'].append(row)
out['failed'] = bad; json.dump(out, open(os.environ.get('OUT', 'su2v2_check.json'), 'w'), indent=1, default=float)
print('su2v2_check: ' + ('all checks passed' if not bad else f'FAILED {bad}'), flush=True)
