#!/usr/bin/env python3
"""Two-layer variance of saved infinite YC states: for every bond of the four-layer cell, the two-layer
gradient H (A_C(a) A_R(b)) projected on the left null space of A_L(a) and the right null space of A_R(b) -- the matrix
whose SVD edc_ublock.expansion_directions takes -- and its squared norm.  Summed over the four bonds this is the
two-site variance (Hubig, Haegeman, Schollwoeck 2018) with layers as sites: an error measure of the background that
needs no extrapolated energy.  Only the norm is computed (no SVD).

    variance2.py ENGINE_DIR out.json state.pkl [state.pkl ...] [check=1: on the first state also the SVD route, sum of s^2]

States as yc_uniform_gpu.py save= writes them (dims, AC, AL, AR, C, e per cell, c)."""
import sys, os, json, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_ublock as ub
import umps
import big_layers


def gradient_norms(u, cellX, gX, shift, mod):
    """{bond b: squared norm of the projected two-layer gradient} for the bonds inside the pairs of this pairing."""
    out = {}
    for j, (a, b) in enumerate(ub.pairs(u.L, shift)):
        k0, k1, kB = u.cell.kind[a], u.cell.kind[b], cellX.kind[j]; W = ub.overlaps(k0, k1, kB, mod); Wby = {}
        for (qB, q0, q1), w in W.items():
            Wby.setdefault(qB, []).append((q0, q1, w))
        n0 = {q: len(idx) for q, idx in u.cell.q[a].items()}; n1 = {q: len(idx) for q, idx in u.cell.q[b].items()}
        Y = gX._blocks(j, gX.product(j).apply(gX.AC[j])); Z = ub._unmerge(Y, Wby, n0, n1); del Y
        dl, dx, dr = u.dims[a], u.dims[b], u.dims[(b+1) % u.L]; per = {}
        for (i, q0, q1), T in Z.items():
            x = (i[0]+q0[0], (i[1]+q0[1]) % mod); per.setdefault(x, []).append((i, q0, q1, T))
        tot = 0.0; raw = 0.0
        for x, items in per.items():
            rows = sorted({(i, q0) for i, q0, _, _ in items}); cols = sorted({(q1, (x[0]+q1[0], (x[1]+q1[1]) % mod)) for _, _, q1, _ in items})
            ro = {}; r = 0
            for i, q0 in rows:
                ro[(i, q0)] = r; r += dl[i]*n0[q0]
            co = {}; cc = 0
            for q1, jj in cols:
                co[q1] = cc; cc += n1[q1]*dr[jj]
            M = np.zeros((r, cc))
            for i, q0, q1, T in items:
                M[ro[(i, q0)]:ro[(i, q0)]+dl[i]*n0[q0], co[q1]:co[q1]+T.shape[2]*T.shape[3]] = T.reshape(dl[i]*n0[q0], -1)
            raw += float(np.sum(M*M)); Dx = dx.get(x, 0)
            if Dx:
                AL = np.zeros((r, Dx)); AR = np.zeros((Dx, cc))
                for (i, q0), r0 in ro.items():
                    if (i, q0) in u.AL[a]:
                        AL[r0:r0+dl[i]*n0[q0]] = u.AL[a][(i, q0)].reshape(-1, Dx)
                for q1, c0 in co.items():
                    if (x, q1) in u.AR[b]:
                        blk = u.AR[b][(x, q1)]; AR[:, c0:c0+blk.shape[1]*blk.shape[2]] = blk.reshape(Dx, -1)
                M -= AL @ (AL.T @ M); M -= (M @ AR.T) @ AR
            tot += float(np.sum(M*M))
        out[b] = dict(a=a, projected=tot, unprojected=raw)
    return out


if __name__ == '__main__':
    outp = sys.argv[2]; paths = [a for a in sys.argv[3:] if '=' not in a]; kw = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a); check = kw.get('check', '0') == '1'
    st0 = pickle.load(open(paths[0], 'rb')); c = st0['c']; del st0
    big_layers.enable(ed, 12); m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
    mA = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); mB_ = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(7, c, tail=True), start=1))
    merged = {0: (umps.Cell(ed, mA, [2, 3]), ug.Geometry(mA, 2, r0=2)), 1: (umps.Cell(ed, mB_, [3, 4]), ug.Geometry(mB_, 2, r0=3))}
    res = dict(lattice=f'infinite kagome cylinder YC{2*c}', states=[])
    for n, path in enumerate(paths):
        t0 = time.perf_counter(); st = pickle.load(open(path, 'rb')); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
        bd = [int(sum(d.values())) for d in st['dims']]; per = {}; eX = {}
        for shift, (cellX, geoX) in merged.items():
            cp.get_default_memory_pool().free_all_blocks()
            uX = ub.block_uniform(u, cellX, shift); gX = ug.UniformGPU(geoX, uX.dims, batched=False).from_host(uX); gX.environments(tol=1e-12); del uX
            per.update(gradient_norms(u, cellX, gX, shift, u.mod)); eX[shift] = gX.e/nsp; gX.release(); del gX
        cp.get_default_memory_pool().free_all_blocks()
        row = dict(state=path, bond_dimensions=bd, E_per_spin=float(st['e'])/nsp, E_per_spin_merged={str(k): v for k, v in eX.items()},
                   variance2_per_bond={str(b): per[b]['projected'] for b in sorted(per)}, variance2=sum(per[b]['projected'] for b in per),
                   unprojected_per_bond={str(b): per[b]['unprojected'] for b in sorted(per)}, seconds=time.perf_counter()-t0)
        if check and n == 0:                                           # the same numbers from the SVD route of the expansion
            sv = 0.0
            for shift, (cellX, geoX) in merged.items():
                uX = ub.block_uniform(u, cellX, shift); gX = ug.UniformGPU(geoX, uX.dims, batched=False).from_host(uX); gX.environments(tol=1e-12); del uX
                dirs = ub.expansion_directions(u, cellX, gX, shift, u.mod); sv += sum(float(np.sum(d['s']**2)) for b in dirs.values() for d in b['x'].values()); gX.release(); del gX
            row['check_sum_s2'] = sv
            print(f'   check: sum of s^2 from expansion_directions {sv:.6e}, projected norms {row["variance2"]:.6e}, relative difference {abs(sv-row["variance2"])/sv:.1e}', flush=True)
        res['states'].append(row); json.dump(res, open(outp, 'w'), indent=1)
        print(f'{path}: bond dimensions {bd}, energy per spin {row["E_per_spin"]:.9f} (merged pairings ' + ', '.join(f'{v:.9f}' for v in eX.values()) + f'); two-layer variance {row["variance2"]:.4e} '
              f'(per bond ' + ', '.join(f'{v:.3e}' for v in row['variance2_per_bond'].values()) + f'), {row["seconds"]:.0f} s', flush=True)
    print('variance2: done', flush=True)
