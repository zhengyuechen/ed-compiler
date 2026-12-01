#!/usr/bin/env python3
"""The Hamiltonian in the span of saved states (edc_dmrg_combine), pair by pair, written to a file after every pair.

    ritz.py Lx c out.json [gpu] [mirror] [prior=old.json] file.npz [file.npz ...]       files in order of importance: the leading block is finished first

prior=old.json: an earlier output of this script; energies and pairs of states named there are copied from it, not
recomputed (for enlarging a subspace: put the old states first, the leading blocks then repeat the old levels).

mirror: a file named <name>_M.npz is the exact mirror image of <name>.npz (edc_dmrg_mirror).  Then <a'|b'> = <a|b>,
<a'|H|b'> = <a|H|b> (the map is unitary and commutes with H), <a|b'> = <a'|b> (the map squares to one on these real
states; seen to 1e-11 in a test run) and E(a') = E(a): such pairs and energies are copied, not recomputed.

Per pair: <a|b>, <a|H|b> and the two sum-rule checks.  When a leading block of the matrices is complete, its Ritz levels
are printed; at the end the levels of every leading block, the coefficients, and <S_z> per layer of the lowest Ritz
states of the full set (from pairwise matrix elements, edc_dmrg_combine.ritz_profiles)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_combine as cb
from edc_dmrg_excited import Stored

Lx, c = int(sys.argv[1]), int(sys.argv[2]); outf = sys.argv[3]; rest = sys.argv[4:]; flags = [x for x in rest if x in ('gpu', 'mirror') or x.startswith('prior=')]; files = [x for x in rest if x not in flags]
gpu = 'gpu' in flags; mir = 'mirror' in flags; prior = next((json.load(open(x[6:])) for x in flags if x.startswith('prior=')), None)
if gpu:
    import edc_dmrg_gpu3 as e3; cls = e3.DMRGGPU3
else:
    cls = ed.DMRG
model = ed.Model(ed.kagome_cylinder(Lx, c)); h0 = st.read_head(files[0]); eng = cls(model, h0['nup'], h0['K']); xp = cb._xp(eng); m = len(files)
names = [os.path.basename(f)[:-4] for f in files]
image = {}                                                              # index -> index of its mirror image (both ways)
if mir:
    for i, nm in enumerate(names):
        if nm.endswith('_M') and nm[:-2] in names:
            j = names.index(nm[:-2]); image[i] = j; image[j] = i
pidx = {i: prior['names'].index(nm) for i, nm in enumerate(names) if prior and nm in prior['names']}    # index -> index in the prior output
done = {}; stored = [Stored(eng, f, 0.0, xp) for f in files]; E = np.zeros(m); S = np.eye(m); H = np.zeros((m, m)); chk = 0.0; t0 = time.perf_counter()


def ritz(k, drop=1e-6):
    w, V = np.linalg.eigh(S[:k, :k]); keep = w > drop; X = V[:, keep]/np.sqrt(w[keep]); lev, C = np.linalg.eigh(X.T @ H[:k, :k] @ X)
    return lev, X @ C, w


def dump(extra=None):
    json.dump(dict(names=names, E=E.tolist(), S=S.tolist(), H=H.tolist(), checks=chk, **(extra or {})), open(outf, 'w'), indent=1)


for a in range(m):
    if a in pidx:
        E[a] = prior['E'][pidx[a]]; H[a, a] = E[a]; print(f'{names[a]:12s} E = {E[a]:.8f}  (copied from the prior output; file: {st.read_head(files[a])["energy"]:.8f})', flush=True); continue
    if a in image and image[a] < a:
        E[a] = E[image[a]]; H[a, a] = E[a]; print(f'{names[a]:12s} E = {E[a]:.8f}  (copied from its mirror image; file: {st.read_head(files[a])["energy"]:.8f})', flush=True); continue
    E[a] = cb.ritz_state(eng, [stored[a]], [1.0]); H[a, a] = E[a]; print(f'{names[a]:12s} E = {E[a]:.8f}  (file: {st.read_head(files[a])["energy"]:.8f})  {time.perf_counter()-t0:.0f} s', flush=True)
blocks = {}
for b in range(1, m):
    for a in range(b):
        if a in pidx and b in pidx:
            S[a, b] = S[b, a] = prior['S'][pidx[a]][pidx[b]]; H[a, b] = H[b, a] = prior['H'][pidx[a]][pidx[b]]; done[(a, b)] = 1
            print(f'<{names[a]}|{names[b]}> = {S[a, b]:+.6f}   <a|H|b> - <a|b>(E_a+E_b)/2 = {H[a, b]-S[a, b]*(E[a]+E[b])/2:+.3e}   (copied from the prior output)', flush=True); dump(); continue
        key = (min(image[a], image[b]), max(image[a], image[b])) if (a in image and b in image) else None
        if key is not None and key in done:
            S[a, b] = S[b, a] = S[key]; H[a, b] = H[b, a] = H[key]; done[(a, b)] = 1
            print(f'<{names[a]}|{names[b]}> = {S[a, b]:+.6f}   <a|H|b> - <a|b>(E_a+E_b)/2 = {H[a, b]-S[a, b]*(E[a]+E[b])/2:+.3e}   (copied from <{names[key[0]]}|{names[key[1]]}>)', flush=True); dump(); continue
        N = {}; EN = {}
        for sg in (1.0, -1.0):
            dims, T, norm = cb.combine(eng, [stored[a], stored[b]], [1.0, sg]); st.install(eng, dims, T, 0); N[sg] = norm*norm; EN[sg] = st.energy(eng, 0)[0]
        S[a, b] = S[b, a] = (N[1.0]-N[-1.0])/4; H[a, b] = H[b, a] = (N[1.0]*EN[1.0]-N[-1.0]*EN[-1.0])/4
        c1 = abs((N[1.0]+N[-1.0])/2-2); c2 = abs((N[1.0]*EN[1.0]+N[-1.0]*EN[-1.0])/2-(E[a]+E[b])); chk = max(chk, c1, c2); done[(a, b)] = 1
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
        print(f'<{names[a]}|{names[b]}> = {S[a, b]:+.6f}   <a|H|b> - <a|b>(E_a+E_b)/2 = {H[a, b]-S[a, b]*(E[a]+E[b])/2:+.3e}   checks {c1:.1e} {c2:.1e}   {time.perf_counter()-t0:.0f} s', flush=True); dump()
    lev, vec, w = ritz(b+1); blocks[b+1] = dict(levels=lev.tolist(), vectors=vec.tolist(), S_eigenvalues=w.tolist())
    print(f'  Ritz levels of the first {b+1} states ({len(lev)} kept): ' + ' '.join(f'{x:.8f}' for x in lev[:6]) + '   above the lowest: ' + ' '.join(f'{x-lev[0]:.6f}' for x in lev[1:6]), flush=True); dump(dict(blocks=blocks))
lev, vec, w = ritz(m); del eng, stored
if xp is not np:
    xp.get_default_memory_pool().free_all_blocks()
prof, Z = cb.ritz_profiles(model, files, vec, cls=cls)        # <S_z(layer)> of the Ritz states from pairwise matrix elements (no summed state)
for k in range(min(5, len(lev))):
    print(f'Ritz state {k}: level {lev[k]:.8f} ({lev[k]-lev[0]:+.6f}); coefficients ' + ' '.join(f'{n} {x:+.3f}' for n, x in zip(names, vec[:, k])))
    print('   S_z per ring: ' + ' '.join(f'{x:+.3f}' for x in prof[k][0::2])); print('   S_z between:  ' + ' '.join(f'{x:+.3f}' for x in prof[k][1::2]), flush=True)
dump(dict(blocks=blocks, ritz_levels=lev.tolist(), ritz_vectors=vec.tolist(), ritz_layer_sz=prof.tolist(), layer_sz_matrix=Z.tolist()))
print('done')
