#!/usr/bin/env python3
"""Overlaps, the Hamiltonian and the left end block B_L in the span of saved states (kagome gap stage 4).

    bond_matrix.py Lx c out.json [end=x] [endL=x] [mirror] [profiles=0] file.npz [file.npz ...]

B_L = sum of S_i.S_j over the 4c bonds of layers 0 and 1 (the end ring and the row of bonds to its neighbouring layer,
explore/kagome_gap/s4lat.py): invariant under the translation around the cylinder.  The model is H(end, endL) =
H0 + end (B_L + B_R) + endL B_L; the files must have been saved with the same end, endL (lattice hash).

Per state a: E_a and <a|B_L|a>.  Per pair, from the two sums |a> +- |b> (norm^2 N+-, energy E+-, block value B+-):
    <a|b> = (N+ - N-)/4,   <a|H|b> = (N+ E+ - N- E-)/4,   <a|B_L|b> = (N+ B+ - N- B-)/4,
with the sum rules (N+ + N-)/2 = 2, (N+ E+ + N- E-)/2 = E_a + E_b, (N+ B+ + N- B-)/2 = B_aa + B_bb as checks.
<psi|B_L|psi> of a state with its centre on layer 0: the centre is moved to layer 2 without truncation, then the left
environment LH[2] is the Hamiltonian of layers 0 and 1 in the kept basis = (1 + end + endL) B_L.

Every pair is computed (B_L is not symmetric under the end exchange).  With the flag `mirror`, files <name>_M.npz are taken
as the exact mirror images of <name>.npz and the matrix of the right block follows without more work,
<a|B_R|b> = <a'|B_L|b'> (needs a mirror-closed set and end exchange symmetry of H: endL = 0).

Output: the matrices, the Ritz levels (directions of the overlap matrix below 1e-6 dropped), B_L (and B_R) in the Ritz
basis, and <S_z> per layer of the Ritz states with their central windows of 56 and 64 spins (profiles=0 skips them)."""
import sys, os, json, time
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', '..')); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap'))
import numpy as np, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_combine as cb
from edc_dmrg_excited import Stored
import s4lat


def left_block(eng, nb=2):
    """<H(layers 0 ... nb-1)> of the state in eng (centre on layer 0 on entry, on layer nb on return; nothing truncated)."""
    for r in range(nb):
        eng.move_right(r, 10**9, 0.0)
    p = eng.plan[nb]; M = np.asarray(eng.M[nb]); M = M/np.linalg.norm(M); LH = np.asarray(eng.LH[nb]); el = 0.0
    for i in range(p.nL):
        Di, Ci = int(p.DL[i]), int(p.C[i])
        if Di and Ci:
            Mi = M[p.Moff[i]:p.Moff[i+1]].reshape(Di, Ci); el += float(np.sum(Mi*(LH[p.LHoff[i]:p.LHoff[i+1]].reshape(Di, Di) @ Mi)))
    return el


def matrices(model, files, scale=1.0, log=print, dump=None):
    """E, S, H, B (the left block divided by `scale`) and the largest sum-rule deviations, pair by pair."""
    h0 = st.read_head(files[0]); eng = ed.DMRG(model, h0['nup'], h0['K']); m = len(files); names = [os.path.basename(f)[:-4] for f in files]
    stored = [Stored(eng, f, 0.0, np) for f in files]; E = np.zeros(m); S = np.eye(m); H = np.zeros((m, m)); B = np.zeros((m, m)); chk = [0.0, 0.0, 0.0]; t0 = time.perf_counter()
    for a in range(m):
        E[a] = cb.ritz_state(eng, [stored[a]], [1.0]); H[a, a] = E[a]; B[a, a] = left_block(eng)/scale
        log(f'{names[a]}: E = {E[a]:.10f} (file {st.read_head(files[a])["energy"]:.10f}), <B_L> = {B[a, a]:+.8f}   {time.perf_counter()-t0:.0f} s')
    for b in range(1, m):
        for a in range(b):
            N = {}; EN = {}; BN = {}
            for sg in (1.0, -1.0):
                dims, T, norm = cb.combine(eng, [stored[a], stored[b]], [1.0, sg]); st.install(eng, dims, T, 0); N[sg] = norm*norm; EN[sg] = st.energy(eng, 0)[0]; BN[sg] = left_block(eng)/scale
            S[a, b] = S[b, a] = (N[1.0]-N[-1.0])/4; H[a, b] = H[b, a] = (N[1.0]*EN[1.0]-N[-1.0]*EN[-1.0])/4; B[a, b] = B[b, a] = (N[1.0]*BN[1.0]-N[-1.0]*BN[-1.0])/4
            c = [abs((N[1.0]+N[-1.0])/2-2), abs((N[1.0]*EN[1.0]+N[-1.0]*EN[-1.0])/2-(E[a]+E[b])), abs((N[1.0]*BN[1.0]+N[-1.0]*BN[-1.0])/2-(B[a, a]+B[b, b]))]
            chk = [max(x, y) for x, y in zip(chk, c)]
            log(f'<{names[a]}|{names[b]}> = {S[a, b]:+.6f}   <a|H|b> - <a|b>(E_a+E_b)/2 = {H[a, b]-S[a, b]*(E[a]+E[b])/2:+.3e}   <a|B_L|b> = {B[a, b]:+.6f}   '
                f'checks {c[0]:.1e} {c[1]:.1e} {c[2]:.1e}   {time.perf_counter()-t0:.0f} s')
            if dump:
                dump(dict(names=names, E=E.tolist(), S=S.tolist(), H=H.tolist(), BL=B.tolist(), checks=chk, pairs_done=[b, a]))
    return names, E, S, H, B, chk


def ritz(S, H, drop=1e-6):
    w, V = np.linalg.eigh(S); keep = w > drop; X = V[:, keep]/np.sqrt(w[keep]); lev, C = np.linalg.eigh(X.T @ H @ X)
    return lev, X @ C, w


if __name__ == '__main__':
    Lx, c = int(sys.argv[1]), int(sys.argv[2]); outf = sys.argv[3]; rest = sys.argv[4:]
    opt = dict(a.split('=', 1) for a in rest if '=' in a); mir = 'mirror' in rest; files = [a for a in rest if '=' not in a and a != 'mirror']
    end, endL = float(opt.get('end', 0)), float(opt.get('endL', 0)); lat = s4lat.lattice(Lx, c, s4lat.end_rows(Lx, end, endL)); model = ed.Model(lat)
    log = lambda s: print(s, flush=True); meta = dict(lattice=lat.name, N=lat.N, Lx=Lx, c=c, end=end, endL=endL, files=files)
    names, E, S, H, B, chk = matrices(model, files, 1.0+end+endL, log, lambda d: json.dump(dict(meta, **d), open(outf, 'w'), indent=1))
    lev, C, w = ritz(S, H); m = len(files); out = dict(meta, names=names, E=E.tolist(), S=S.tolist(), H=H.tolist(), BL=B.tolist(), checks=chk, S_eigenvalues=w.tolist(),
                                                     ritz_levels=lev.tolist(), ritz_vectors=C.tolist(), BL_ritz=(C.T @ B @ C).tolist())
    log(f'sum-rule checks: norm {chk[0]:.1e}, H {chk[1]:.1e}, B_L {chk[2]:.1e};  eigenvalues of the overlap matrix: ' + ' '.join(f'{x:.4f}' for x in w))
    k = min(len(lev), 6); log('Ritz levels: ' + ' '.join(f'{x:.8f}' for x in lev[:k]) + '   above the lowest: ' + ' '.join(f'{x-lev[0]:.6f}' for x in lev[1:k]))
    BLr = C.T @ B @ C
    if mir and not endL:
        img = [names.index(nm[:-2]) if nm.endswith('_M') and nm[:-2] in names else (names.index(nm + '_M') if nm + '_M' in names else None) for nm in names]
        if all(i is not None for i in img):
            BR = B[np.ix_(img, img)]; out.update(BR=BR.tolist(), BR_ritz=(C.T @ BR @ C).tolist(), mirror_checks=dict(S=float(np.abs(S - S[np.ix_(img, img)]).max()), H=float(np.abs(H - H[np.ix_(img, img)]).max())))
            log(f'mirror relations <a\'|b\'> = <a|b>: S {out["mirror_checks"]["S"]:.1e}, H {out["mirror_checks"]["H"]:.1e}')
        else:
            log('the set is not closed under the mirror map: B_R not formed')
    for i in range(k):
        log(f'Ritz state {i}: level {lev[i]:.8f} ({lev[i]-lev[0]:+.6f}); coefficients ' + ' '.join(f'{x:+.3f}' for x in C[:, i]) + f';  <B_L> = {BLr[i, i]:+.6f}'
            + (f', <B_R> = {out["BR_ritz"][i][i]:+.6f}' if 'BR_ritz' in out else ''))
    log('B_L between the Ritz states (rows, columns = the lowest %d):' % k)
    for i in range(k):
        log('   ' + ' '.join(f'{BLr[i, j]:+.6f}' for j in range(k)))
    json.dump(out, open(outf, 'w'), indent=1)
    if opt.get('profiles', '1') != '0':
        prof, Z = cb.ritz_profiles(model, files, C); sizes = [len(y) for y in lat.layers]; out.update(ritz_layer_sz=prof.tolist(), layer_sz_matrix=Z.tolist(), layer_sizes=sizes, windows={})
        for i in range(k):
            w56 = s4lat.window(sizes, prof[i], 56); w64 = s4lat.window(sizes, prof[i], 64); tot = float(prof[i].sum()); out['windows'][str(i)] = dict(w56=w56, w64=w64)
            log(f'Ritz state {i}: S_z of the central {w56[1]} spins {w56[0]:+.4f} (uniform {tot*w56[1]/lat.N:.4f}), central {w64[1]} spins {w64[0]:+.4f} (uniform {tot*w64[1]/lat.N:.4f}); '
                f'largest left-right difference per layer {np.abs(prof[i]-prof[i][::-1]).max():.4f}\n   S_z per layer: ' + ' '.join(f'{x:+.3f}' for x in prof[i]))
        json.dump(out, open(outf, 'w'), indent=1)
    log('done')
