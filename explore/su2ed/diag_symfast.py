#!/usr/bin/env python3
"""Fold kernel of su2ed_symfast against a Python fold with su2ed_sym.BlockAction.apply (kagome 12)."""
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_sym as SY, su2ed_symfast as SF
A1, A2 = (2, 0), (0, 2)
for St in (0, 1):
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    host = S.KagomeSU2(A1, A2, K=P.zero, Stot=St, part=P, Apart=AB.reduced())
    PG = PGm.PointGroup(host, log=lambda *x: None)
    chars = host.cl.irrep_table(P.ks[P.zero], PG.little)['X0']
    B = SF.SymBlocks(host, AB, chars, PG)
    BA = SY.BlockAction(host, AB, PG)
    z = np.random.default_rng(2).standard_normal(host.dim)
    v = np.zeros(B.n); B.fold(z, v)
    vr = np.zeros(B.n)
    bases = {}
    for bi, (lab, sh, o) in enumerate(host.blocks):
        bases.setdefault(lab[:3], {})[lab[3]] = bi
    seen = set(); o = 0; bad = 0
    for b0 in sorted(bases):
        if b0 in seen:
            continue
        members = sorted({BA.image(g, b0) for g in PG.little}); seen.update(members)
        t12s = S.couplings(*(b0[a][0] for a in range(3)), host.tS)
        ne = int(np.prod(host.blocks[bases[b0][t12s[0]]][1]))
        Y = np.zeros((len(t12s), ne))
        for g in PG.little:
            for b in members:
                if BA.image(g, b) != b0:
                    continue
                t12b = BA.recouple(g, b)[0]
                Z = np.stack([z[host.blocks[bases[b][t]][2]:host.blocks[bases[b][t]][2] + ne] for t in t12b])
                Y += float(complex(chars[g]).real) * BA.apply(g, b, Z)[1]
        off = int(B.ovoff[o])
        vr[off:off + Y.size] = np.sqrt(len(members)) * Y.reshape(-1)
        d = float(np.abs(v[off:off + Y.size] - vr[off:off + Y.size]).max())
        if d > 1e-12 and bad < 5:
            bad += 1
            dims = host.blocks[bases[b0][t12s[0]]][1]
            print(f'S={St} orbit {o} rep {b0} dims {dims} n12 {len(t12s)} size {len(members)}: diff {d:.2e}')
            for g in PG.little:
                for b in members:
                    if BA.image(g, b) == b0:
                        print('   g', g, 'sigma', PG.maps[g][0].tolist(), 'src', b)
        o += 1
    print(f'S={St}: fold kernel vs python max diff {np.abs(v - vr).max():.2e} over {o} orbits')
