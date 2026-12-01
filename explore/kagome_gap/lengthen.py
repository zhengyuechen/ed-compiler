#!/usr/bin/env python3
"""Kagome gap stage 4: a saved state of a YC cylinder with Lx rings written on a cylinder with Lx + 2 rings.

    lengthen.py ENGINE_DIR src.npz Lx c out.npz [cut=b] [rings=2]

The source state is cut at bond b (between layers b - 1 and b; default: the middle bond, b = number of layers // 2
rounded to an even number, so that a ring follows the cut) and 2 rings = 4 layers are put in.  Every inserted layer is
in one fixed state of its own, a total-spin singlet:
    ring (2c spins)            the ground state of the ring's own bonds (S = 0);
    layer between rings (c spins)  the singlet of the lowest momentum label that has one (c = 4: k = 0).
The new state is the product  |left part> (x) |inserted layers> (x) |right part>  with the Schmidt values of the source at
the cut: tensors of the source layers unchanged, tensor of an inserted layer = identity on the bond times its layer
state, labels of the bonds right of the cut shifted by the up spins and momenta put in.  Consequences, all exact:
bond dimensions unchanged; total S_z unchanged; momentum K changed by the sum of the inserted momentum labels (0 for
c = 4); <S_z> of every source layer unchanged, 0 on the inserted layers; every inserted layer uncorrelated with the
rest, so the energy is  E(source) - <bonds across the cut>(source) + sum of the inserted rings' own energies.
cut=b cuts between layers b - 1 and b; the end exchange maps layer l of a source with n layers to n - 1 - l, so the
mirror image of cut b is cut n - b (17 layers: 8 <-> 9).  For an exact mirror partner take the mirror image of the
lengthened state.  The period of the YC lattice along the axis is 2 rings (the layers between rings alternate between two positions), so
`rings` must be even.
cut=0 (cut=n) puts the new layers at the left (right) end: the whole source state stays as it is, nothing is cut, and the
energy is E(source) + the inserted rings' own energies.

    eng, info = lengthen(old, model_new, b=None, cls=ed.DMRG)     old: an engine holding the source state

Check: check_lengthen.py (product-basis vectors on 22 spins; YC8 32 -> 56 spins)."""
import sys, os, json
import numpy as np


def singlet(kind, ring):
    """(q, a): label q = (m, k) and real coefficients a over kind.blocks[q] of the layer state to insert."""
    import scipy.sparse as sp
    n = kind.n; assert n % 2 == 0, 'layers with an odd number of spins have no singlet'
    S2 = sp.csr_matrix((kind.S, kind.S))
    for a in range(n):
        for b in range(n):
            S2 = S2 + kind.sz[a] @ kind.sz[b] + 0.5*(kind.sp[a] @ kind.sm_[b] + kind.sm_[a] @ kind.sp[b])

    def block(O, q):
        idx = kind.blocks[q]; o, i, v = O if isinstance(O, tuple) else kind.transform(O, 0, 0); pos = {int(s): t for t, s in enumerate(idx)}
        B = np.zeros((len(idx), len(idx)))
        for oo, ii, vv in zip(o, i, v):
            if int(oo) in pos and int(ii) in pos:
                assert abs(complex(vv).imag) < 1e-9; B[pos[int(oo)], pos[int(ii)]] = complex(vv).real
        return B
    best = None
    for q in sorted(k for k in kind.blocks if k[0] == n//2):
        s2 = block(S2, q); assert np.abs(s2 - s2.T).max() < 1e-9
        if ring:
            w, V = np.linalg.eigh(block(kind.H, q)); cand = (w[0], q, V[:, 0])
            if best is None or cand[0] < best[0] - 1e-9:
                best = cand
        else:
            w, V = np.linalg.eigh(s2)
            if w[0] < 1e-9:
                assert len(w) == 1 or w[1] > 1e-6, f'more than one singlet with label {q}'
                best = (0.0, q, V[:, 0]); break
    assert best is not None, 'no singlet found'
    e, q, a = best; s2 = block(S2, q); assert abs(a @ s2 @ a) < 1e-8, f'inserted layer state is not a singlet: S(S+1) = {a @ s2 @ a}'
    return q, a/np.linalg.norm(a), float(e)


def lengthen(old, model_new, b=None, cls=None):
    import edc_dmrg as ed, edc_dmrg_state as st
    cls = cls or ed.DMRG; mo = old.model; n = old.n; n2 = model_new.n; ins = n2 - n; mod = mo.mod
    assert ins > 0 and ins % 4 == 0 and model_new.c == mo.c and model_new.mod == mod, 'put in whole periods of the lattice (2 rings = 4 layers)'
    if b is None:
        b = 2*((n//2 + 1)//2)
    assert 0 <= b <= n
    co = st.canonical(old)['centre']; assert co is not None, 'the source is not in a canonical form'
    nup, K = int(old.bond[n].m[0]), int(old.bond[n].k[0])
    src = lambda l: l if l < b else (None if l < b+ins else l-ins)        # new layer -> source layer
    for l in range(n2):                                                # the source layers keep their kind of layer (same basis, same own bonds)
        if src(l) is not None:
            ko = mo.kinds[mo.site_kind[src(l)]]; kn = model_new.kinds[model_new.site_kind[l]]
            assert kn.n == ko.n and kn.sub == ko.sub and all(np.array_equal(x, y) for x, y in zip(kn.H, ko.H)) and np.array_equal(kn.Ur, ko.Ur), f'layer {l}: another kind of layer'
    states = [singlet(model_new.kinds[model_new.site_kind[b+t]], (b+t) % 2 == 0) for t in range(ins)]
    cm = np.concatenate([[0], np.cumsum([q[0] for q, a, e in states])]); ck = np.concatenate([[0], np.cumsum([q[1] for q, a, e in states])])
    eng = cls(model_new, nup + int(cm[-1]), (K + int(ck[-1])) % mod)
    maps = []
    for r in range(n2+1):                                              # new bond r <- source bond rs with the labels shifted by (dm, dk)
        rs, t = (r, 0) if r <= b else ((b, r-b) if r < b+ins else (r-ins, ins)); bo, bn = old.bond[rs], eng.bond[r]
        j = bn.lookup(bo.m + int(cm[t]), (bo.k + int(ck[t])) % mod); used = bo.dims > 0
        assert np.all(j[used] >= 0) and len(set(j[used].tolist())) == int(used.sum()), f'labels of bond {r} do not match'
        d = np.zeros(bn.n, dtype=np.int32); d[j[used]] = bo.dims[used]; bn.dims[:] = d; maps.append(j)
    tensors = [None]*n2
    for l in range(n2):
        pn = ed.Plan(model_new, l, eng.bond[l], eng.bond[l+1]); Mn = np.zeros(pn.size); ls = src(l)
        if ls is None:                                                 # inserted layer: identity on the bond times its state
            q, a, e = states[l-b]; idx = model_new.kinds[model_new.site_kind[l]].blocks[q]
            for i in np.nonzero(pn.DL)[0]:
                D = int(pn.DL[i]); B = Mn[pn.Moff[i]:pn.Moff[i+1]].reshape(D, int(pn.C[i]))
                for u, au in zip(idx, a):
                    assert pn.cst[i, u] >= 0 and int(pn.cw[i, u]) == D, f'layer {l}: the bond dimensions do not carry through'
                    B[:, pn.cst[i, u]:pn.cst[i, u]+D] = au*np.eye(D)
        else:                                                          # source layer: same blocks, the engine's own label order
            po = old.plan[ls]; Mo = np.asarray(st._host(old.M[ls]), dtype=np.float64); il, jr = maps[l], maps[l+1]
            for i in np.nonzero(po.DL)[0]:
                Di = int(po.DL[i]); A = Mo[po.Moff[i]:po.Moff[i+1]].reshape(Di, int(po.C[i])); i2 = int(il[i])
                assert int(pn.DL[i2]) == Di; B = Mn[pn.Moff[i2]:pn.Moff[i2+1]].reshape(Di, int(pn.C[i2]))
                for u in np.nonzero(po.cst[i] >= 0)[0]:
                    j = int(po.mr[i, u]); Dj = int(po.DR[j])
                    if Dj:
                        assert int(pn.mr[i2, u]) == int(jr[j]) and int(pn.cw[i2, u]) == Dj
                        B[:, pn.cst[i2, u]:pn.cst[i2, u]+Dj] = A[:, po.cst[i, u]:po.cst[i, u]+Dj]
        tensors[l] = Mn
    centre = co if co < b else co + ins; dims = [x.dims.copy() for x in eng.bond]
    st.install(eng, dims, tensors, centre, True)
    c2 = st.canonical(eng)['centre']                                   # the centre the engine itself finds (save_state uses it): with new layers at the
    if c2 != centre:                                                   # left end of a state centred on layer 0 that is layer 0 (the old centre has a left bond of size 1)
        centre = c2; st.install(eng, dims, tensors, centre, True)
    info = dict(cut=int(b), inserted_layers=[int(b+t) for t in range(ins)], inserted_labels=[[int(q[0]), int(q[1])] for q, a, e in states],
                inserted_ring_energy=float(sum(e for q, a, e in states)), centre=int(centre), nup=int(nup + cm[-1]), K=int((K + ck[-1]) % mod), K_source=K)
    return eng, info


if __name__ == '__main__':
    V = sys.argv[1]; sys.path.insert(0, V)
    import edc_dmrg as ed, edc_dmrg_state as st
    f, Lx, c, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; opt = dict(a.split('=', 1) for a in sys.argv[6:]); rings = int(opt.get('rings', 2))
    mo = ed.Model(ed.kagome_cylinder(Lx, c)); mn = ed.Model(ed.kagome_cylinder(Lx + rings, c))
    old = st.load_state(f, mo, environments=False); zo = np.array(st.layer_sz(old)); Eo = old.loaded['energy']
    eng, info = lengthen(old, mn, int(opt['cut']) if 'cut' in opt else None); b = info['cut']; ins = len(info['inserted_layers'])
    z = np.array(st.layer_sz(eng)); E, nrm, res = st.energy(eng, info['centre']); can = st.canonical(eng)
    info.update(source=os.path.abspath(f), source_energy=Eo, energy=E, norm=nrm, layer_sz=z.tolist(),
                source_layers_sz_difference=float(np.abs(np.concatenate([z[:b] - zo[:b], z[b+ins:] - zo[b:]])).max()), inserted_layers_sz=float(np.abs(z[b:b+ins]).max()),
                canonical_centre=can['centre'], canonical_left=float(max([0.0] + list(can['left'][:info['centre']]))), canonical_right=float(max([0.0] + list(can['right'][info['centre']+1:]))))
    st.save_state(eng, out, lengthened_from=os.path.abspath(f), **{k: info[k] for k in ('cut', 'inserted_layers', 'inserted_labels', 'K_source', 'source_energy')})
    print(json.dumps(info, indent=1)); print('wrote', out)
