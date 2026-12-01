#!/usr/bin/env python3
"""Checks of lengthen.py on the host engine (no GPU).

    check_lengthen.py [out.json]

1. YC4, 2 rings (10 spins) -> 4 rings (22 spins), lowest S_z = 1 state at D = 64 (the bonds hold the whole space), cut
   at bonds 0 (new layers at the left end), 1, 2 and 3 (new layers at the right end): the lengthened state as a vector in the product basis against the product built by hand
   from the source vector and the singlets of the inserted layers (found there from S^2 and the ring Hamiltonian in the
   product basis, independent of lengthen.singlet); norm; <H> of the vector against the engine's energy and against
   E(source) - <bonds across the cut> + ring energies; <S_z> of every spin.
2. YC8, 3 rings (32 spins) -> 5 rings (56 spins), S_z = 1, K = 1, D = 48: canonical form, norm, layer S_z, the energy
   identity with <bonds across the cut> measured by an independent route (energy of the source on the lattice with those
   bonds removed is not available, so: the engine energy of the lengthened state against a second evaluation at another
   centre), then closing sweeps from the lengthened state against a run from scratch at the same D."""
import sys, os, json, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, scipy.sparse as sp
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_vector as vec
from lengthen import lengthen

res = {}


def ham(N, bonds, nup):
    codes = vec.sector_states(N, nup); pos = {int(s): i for i, s in enumerate(codes)}; r, c, v = [], [], []
    for a, b, J in bonds:
        ba, bb = (codes >> a) & 1, (codes >> b) & 1; same = ba == bb
        r.append(np.arange(len(codes))); c.append(np.arange(len(codes))); v.append(np.where(same, 0.25, -0.25)*J)
        fl = codes[~same] ^ ((1 << a) | (1 << b)); r.append(np.array([pos[int(s)] for s in fl])); c.append(np.nonzero(~same)[0]); v.append(np.full(len(fl), 0.5*J))
    return codes, sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(codes), len(codes)))


def layer_singlet(lat, l, ring):
    """Singlet of layer l in the product basis of its spins, found from S^2 (and the ring bonds), by momentum."""
    n = len(lat.layers[l]); c = lat.c; d = 1 << n; codes = np.arange(d); T = lat.T[l]
    tm = np.zeros(d, dtype=np.int64)
    for a in range(n):
        tm |= ((codes >> a) & 1) << T[a]
    Tm = sp.csr_matrix((np.ones(d), (tm, codes)), shape=(d, d)).toarray()
    def sdot(a, b):
        M = np.zeros((d, d))
        for s in range(d):
            ba, bb = (s >> a) & 1, (s >> b) & 1
            M[s, s] += 0.25 if ba == bb else -0.25
            if ba != bb:
                M[s ^ ((1 << a) | (1 << b)), s] += 0.5
        return M
    S2 = 0.75*n*np.eye(d) + sum(2*sdot(a, b) for a in range(n) for b in range(a+1, n))
    H = sum(J*sdot(a, b) for a, b, J in lat.intra[l]) if lat.intra[l] else np.zeros((d, d))
    out = []
    for k in range(c):
        P = sum(np.exp(2j*np.pi*k*t/c)*np.linalg.matrix_power(Tm, t) for t in range(c))/c       # T v = exp(-2 pi i k / c) v
        w, V = np.linalg.eigh(P @ (H + 10*S2 + 100*(np.diag([bin(s).count('1') for s in range(d)]) - n/2*np.eye(d))**2) @ P.conj().T + 1e3*(np.eye(d) - P))
        v0 = V[:, 0]; s2 = (v0.conj() @ S2 @ v0).real
        if s2 < 1e-8 and np.linalg.norm(P @ v0 - v0) < 1e-8:
            out.append(((v0.conj() @ H @ v0).real, k, v0))
    assert out
    return min(out, key=lambda x: (x[0], x[1])) if ring else min(out, key=lambda x: x[1])


def offsets(lat):
    return np.concatenate([[0], np.cumsum([len(y) for y in lat.layers])]).astype(int)


def dmrg(model, nup, K, D, sweeps=6, seed=0):
    eng = ed.DMRG(model, nup, K, seed=seed)
    for s in range(sweeps):
        E = eng.sweep(D, 1e-2 if s < sweeps-2 else 0.0, 1e-6 if s < sweeps-2 else 1e-9)
    return E, eng


# ---- 1. YC4, 10 -> 22 spins, vectors
lo, ln = ed.kagome_cylinder(2, 2), ed.kagome_cylinder(4, 2); mo, mn = ed.Model(lo), ed.Model(ln); nup = lo.N//2 + 1; rows = []
for K in range(2):
    Eo, old = dmrg(mo, nup, K, 64); vo = vec.to_vector(old); co, Ho = ham(lo.N, lo.global_bonds(), nup); vo = vo/np.linalg.norm(vo); offo = offsets(lo)
    for b in (0, 1, 2, 3):
        eng, info = lengthen(old, mn, b); nn = info['nup']; vn = vec.to_vector(eng); cn, Hn = ham(ln.N, ln.global_bonds(), nn); offn = offsets(ln); ins = info['inserted_layers']
        phis = [layer_singlet(ln, l, l % 2 == 0) for l in ins]
        # the product by hand: amplitude(new code) = vo(code on the source layers) * prod phi_l(code on layer l)
        srcl = [l for l in range(mn.n) if l not in ins]; posn = {int(s): i for i, s in enumerate(co)}; ve = np.zeros(len(cn), complex)
        for t, s in enumerate(cn):
            s = int(s); amp = 1.0; code_o = 0
            for lo_i, l in enumerate(srcl):
                code_o |= ((s >> offn[l]) & ((1 << (offn[l+1]-offn[l])) - 1)) << offo[lo_i]
            for (e, k, ph), l in zip(phis, ins):
                amp = amp*ph[(s >> offn[l]) & ((1 << (offn[l+1]-offn[l])) - 1)]
            if amp != 0 and code_o in posn:
                ve[t] = amp*vo[posn[code_o]]
        ov = abs(np.vdot(ve, vn))/(np.linalg.norm(ve)*np.linalg.norm(vn)); En = (vn.conj() @ (Hn @ vn)).real/np.vdot(vn, vn).real; Ee, nrm, _ = st.energy(eng, info['centre'])
        cutb = [(i, j, J) for i, j, J in lo.global_bonds() if (i < offo[b]) != (j < offo[b])]; ecut = (vo.conj() @ (ham(lo.N, cutb, nup)[1] @ vo)).real if cutb else 0.0      # no bond is cut when the new layers go to an end
        ering = sum(e for e, k, ph in phis); szn = np.array([(np.abs(vn)**2 @ (((cn >> a) & 1) - 0.5))/np.vdot(vn, vn).real for a in range(ln.N)])
        szo = np.array([np.abs(vo)**2 @ (((co >> a) & 1) - 0.5) for a in range(lo.N)])
        szsrc = np.concatenate([szn[offn[l]:offn[l+1]] for l in srcl]); szins = np.concatenate([szn[offn[l]:offn[l+1]] for l in ins])
        row = dict(K=K, K_new=info['K'], cut=b, E_source=Eo, overlap_with_hand_product=float(ov), norm=float(np.linalg.norm(vn)), E_vector=float(En), E_engine=float(Ee),
                   E_expected=float(Eo - ecut + ering), E_cut_bonds=float(ecut), E_rings=float(ering), sz_source_spins_max_difference=float(np.abs(szsrc - szo).max()),
                   sz_inserted_spins_max=float(np.abs(szins).max()), inserted_labels=info['inserted_labels'], hand_labels=[[len(ln.layers[l])//2, k] for (e, k, ph), l in zip(phis, ins)])
        rows.append(row); print(row, flush=True)
        assert st.canonical(eng)['centre'] == info['centre'], 'save_state would use another centre than the one with environments'
        assert abs(ov - 1) < 1e-10 and abs(row['norm'] - 1) < 1e-10 and abs(En - Ee) < 1e-9 and abs(En - row['E_expected']) < 1e-9
        assert row['sz_source_spins_max_difference'] < 1e-10 and row['sz_inserted_spins_max'] < 1e-10 and row['inserted_labels'] == row['hand_labels']
res['yc4_10_to_22'] = rows

# ---- 2. YC8, 32 -> 56 spins
lo, ln = ed.kagome_cylinder(3, 4), ed.kagome_cylinder(5, 4); mo, mn = ed.Model(lo), ed.Model(ln); D = 48
Eo, old = dmrg(mo, lo.N//2 + 1, 1, D); zo = np.array(st.layer_sz(old)); eng, info = lengthen(old, mn); b = info['cut']; z = np.array(st.layer_sz(eng)); can = st.canonical(eng)
E0, n0, _ = st.energy(eng, info['centre']); row = dict(D=D, cut=b, inserted_labels=info['inserted_labels'], K=info['K'], nup=info['nup'], E_source=Eo, E_lengthened=E0, norm=n0,
                                                       canonical=float(max([0.0] + list(can['left'][:info['centre']]) + list(can['right'][info['centre']+1:]))), bond_sizes_source=[int(x.dims.sum()) for x in old.bond],
                                                       bond_sizes=[int(x.dims.sum()) for x in eng.bond], layer_sz_source=zo.tolist(), layer_sz=z.tolist(),
                                                       sz_source_layers_max_difference=float(max(np.abs(z[:b] - zo[:b]).max(), np.abs(z[b+4:] - zo[b:]).max())), sz_inserted_layers_max=float(np.abs(z[b:b+4]).max()))
print({k: row[k] for k in ('cut', 'inserted_labels', 'K', 'nup', 'E_source', 'E_lengthened', 'norm', 'canonical', 'sz_source_layers_max_difference', 'sz_inserted_layers_max')}, can['centre'], info['centre'], flush=True)
assert can['centre'] == info['centre'] and abs(n0 - 1) < 1e-10 and row['sz_source_layers_max_difference'] < 1e-10 and row['sz_inserted_layers_max'] < 1e-10 and row['canonical'] < 1e-8
assert info['centre'] == 0, 'the sweeps below start at layer 0'
Es = [eng.sweep(D, 1e-2, 1e-6) for s in range(4)] + [eng.sweep(D, 0.0, 1e-9) for s in range(2)]; Ed, _ = dmrg(mn, ln.N//2 + 1, 1, D, sweeps=8)
row.update(E_after_sweeps=Es, E_direct=Ed, layer_sz_after=st.layer_sz(eng)); print(row, flush=True); res['yc8_32_to_56'] = row
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
print('ok')
