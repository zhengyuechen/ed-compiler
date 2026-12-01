"""S^z=0 analysis of Gutzwiller-projected free-fermion states on kagome tori against exact eigenvectors.

For every closed-shell Z2 sector q of a mean-field ansatz (bond signs s_ij, H_MF = sign * sum s_ij f^dag f):
  vacuum      |q>          amplitude eps(sigma) det[occ](U) det[occ](D)
  singlet p-h |q; k->l,s>  amplitude eps ( det[occ_{k->l}](U) det[occ](D) + det[occ](U) det[occ_{k->l}](D) )
  triplet p-h |q; k->l,t>  same with a minus sign  (S^z=0 member of the triplet)
det[occ_{k->l}](U) = (adj(M) B)[k,l], M = occ[U], B = unocc[U]; adj(M) from an SVD (valid for singular M).
Measured: weight of each exact low level in span{vacua}, span{vacua + singlet p-h}, span{triplet p-h},
per sector and for the union of sectors; lattice-symmetry characters of exact levels and of the vacua.
Ansatz choices: hexflux=1,sign=-1 is the U(1) Dirac state [0,pi]; hexflux=0 gives the uniform states;
'random:<seed>' draws independent random bond signs (random Z2 flux pattern) as a null model."""
import sys, json, time, itertools, os
from math import comb
import numpy as np, scipy.linalg as la
import mf, ed
from gutz import site_lists

CL = {'12': ((2, 0), (0, 2)), '18a': ((2, -1), (0, 3)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)),
      '24c': ((2, 0), (0, 4)), '24x1': ((1, 1), (0, 8))}

# ---------------------------------------------------------------- mean-field ansatz
def bond_signs(tor, hexflux=1, seed=None):
    bidx = {b: k for k, b in enumerate(tor.bonds)}
    if seed is not None:
        return np.random.default_rng(seed).integers(0, 2, len(tor.bonds)).astype(np.uint8), bidx
    faces = tor.faces(); A = np.zeros((len(faces), len(tor.bonds)), dtype=np.uint8); rhs = np.zeros(len(faces), dtype=np.uint8)
    for f, (ring, kind) in enumerate(faces):
        for a in range(len(ring)):
            i, j = ring[a], ring[(a + 1) % len(ring)]; A[f, bidx[(min(i, j), max(i, j))]] ^= 1
        rhs[f] = hexflux if kind == 1 else 0
    x, rank = mf.solve_gf2(A, rhs); assert x is not None, 'flux pattern not realisable on this torus'
    return x, bidx

def orbitals(tor, x, bidx, m1, m2, sign):
    h = np.zeros((tor.N, tor.N))
    for b, k in bidx.items():
        s = (-1) ** (int(x[k]) + m1 * tor.wrap[b][0] + m2 * tor.wrap[b][1])
        h[b[0], b[1]] += sign * s; h[b[1], b[0]] += sign * s
    return la.eigh(h)

# ---------------------------------------------------------------- lattice symmetries as site permutations
def site_of(tor, P):
    """Site index from doubled coordinates P = 2R + delta (A:(0,0), B:(1,0), C:(0,1))."""
    p1, p2 = int(P[0]) % 2, int(P[1]) % 2
    s = {(0, 0): 0, (1, 0): 1, (0, 1): 2}[(p1, p2)]
    return tor.site((s, (int(P[0]) - p1) // 2, (int(P[1]) - p2) // 2))[0]

def coords(tor):
    out = [None] * tor.N
    for (s, n1, n2), i in tor.index.items(): out[i] = (2 * n1 + (s == 1), 2 * n2 + (s == 2))
    return out

def symmetries(tor):
    """Translations by a1, a2 and those elements of C6v (about a hexagon centre) that map the torus to itself."""
    xy = coords(tor); bset = set(tor.bonds); ops = {}
    def check(perm):
        if sorted(perm) != list(range(tor.N)): return False
        return all((min(perm[i], perm[j]), max(perm[i], perm[j])) in bset for i, j in tor.bonds)
    for nm, d in (('T1', (2, 0)), ('T2', (0, 2))):
        ops[nm] = [site_of(tor, (x + d[0], y + d[1])) for x, y in xy]; assert check(ops[nm])
    c6 = lambda v: (-v[1], v[0] + v[1]); refl = lambda v: (v[1], v[0])
    for k in range(6):
        for r in (0, 1):
            if k == 0 and r == 0: continue
            def g(v, k=k, r=r):
                v = (v[0] - 1, v[1] - 1)
                if r: v = refl(v)
                for _ in range(k): v = c6(v)
                return (v[0] + 1, v[1] + 1)
            try: perm = [site_of(tor, g(v)) for v in xy]
            except KeyError: continue
            if check(perm): ops[('s' if r else '') + 'C6^%d' % k] = perm
    return ops

def perm_index(st, perm):
    y = np.zeros_like(st)
    for i, p in enumerate(perm): y |= ((st >> i) & 1) << p
    return np.searchsorted(st, y)

# ---------------------------------------------------------------- determinants
def det_adjB(M, B):
    """det(M) and adj(M) @ B for stacks of square matrices, through an SVD (works for singular M)."""
    Uu, s, Vt = np.linalg.svd(M); n = s.shape[1]
    sg = np.linalg.det(Uu) * np.linalg.det(Vt)
    pre = np.ones_like(s); suf = np.ones_like(s)
    for i in range(1, n): pre[:, i] = pre[:, i - 1] * s[:, i - 1]
    for i in range(n - 2, -1, -1): suf[:, i] = suf[:, i + 1] * s[:, i + 1]
    adjs = pre * suf
    out = np.einsum('cji,cj,cjl->cil', Vt, adjs, np.einsum('ckj,ckl->cjl', Uu, B))
    return sg * s.prod(axis=1), sg[:, None, None] * out

def span_basis(G, rtol=1e-10):
    gw, gv = la.eigh((G + G.T) / 2); keep = gw > rtol * gw[-1]
    return gv[:, keep] / np.sqrt(gw[keep])

def weights(G, O):
    if G.shape[0] == 0: return np.zeros(O.shape[1]), 0
    Tm = span_basis(G); return ((Tm.T @ O) ** 2).sum(axis=0), Tm.shape[1]

# ---------------------------------------------------------------- main analysis
def lower(s1, s0, psi):
    """S^-_tot acting on a vector of the S^z=+1 sector (bit=1 is a down spin)."""
    out = np.zeros(s0.dim)
    for i in range(s0.N):
        sel = ((s1.st >> i) & 1) == 0
        np.add.at(out, np.searchsorted(s0.st, s1.st[sel] | (1 << i)), psi[sel])
    return out

def complete(V, pidx, tol=1e-6):
    """Enlarge an orthonormal set of degenerate eigenvectors to the full span generated by the lattice symmetries
    (Lanczos started from one vector can miss copies of a degenerate eigenvalue)."""
    V = [V[:, j].copy() for j in range(V.shape[1])]; grew = True
    while grew:
        grew = False
        for ix in pidx.values():
            for j in range(len(V)):
                wv = np.empty_like(V[j]); wv[ix] = V[j]
                for u in V: wv -= (u @ wv) * u
                for u in V: wv -= (u @ wv) * u
                nr = np.linalg.norm(wv)
                if nr > tol: V.append(wv / nr); grew = True
    return np.column_stack(V)

def exact_low(name, tor, nS0, nS1, pidx_of):
    """Returns Sec(S^z=0), E0, and a list of levels dict(E, S, V) with V an orthonormal basis (S^z=0 members)."""
    f = 'ed2_%s_%d_%d.npz' % (name, nS0, nS1); N = tor.N; n = N // 2
    s0 = ed.Sec(N, n, tor.bonds); pidx = pidx_of(s0.st)
    if os.path.exists(f):
        z = np.load(f); cuts = np.cumsum(z['deg'])[:-1]
        return s0, pidx, [dict(E=float(e), S=int(s), V=V) for e, s, V in zip(z['E'], z['S'], np.split(z['V'], cuts, axis=1))]
    if s0.dim <= 1000:
        H = np.column_stack([s0.matvec(e) for e in np.eye(s0.dim)]); w, v = la.eigh(H); w = w[:nS0 + nS1]; v = v[:, :nS0 + nS1]
        ss = np.array([s0.splus_norm2(v[:, m], n) for m in range(len(w))]); raw = [(w[m], int(round((np.sqrt(1 + 4 * ss[m]) - 1) / 2)), v[:, m]) for m in range(len(w))]
        raw = [r for r in raw if r[1] <= 1]
    else:
        w, v = s0.lowest(k=nS0); ss = np.array([s0.splus_norm2(v[:, m], n) for m in range(nS0)])
        raw = [(w[m], 0, v[:, m]) for m in range(nS0) if ss[m] < 0.5]
        s1 = ed.Sec(N, n - 1, tor.bonds); w1, v1 = s1.lowest(k=nS1)
        for m in range(nS1):
            if abs(s1.splus_norm2(v1[:, m], n - 1)) < 1e-6:           # S=1 (S(S+1)-m(m+1)=0)
                y = lower(s1, s0, v1[:, m]); raw.append((w1[m], 1, y / np.linalg.norm(y)))
        del s1, v1
    raw.sort(key=lambda r: (r[0], r[1])); groups = []
    for E, S, vec in raw:
        if groups and abs(E - groups[-1]['E']) < 1e-7 and S == groups[-1]['S']: groups[-1]['vs'].append(vec)
        else: groups.append(dict(E=float(E), S=S, vs=[vec]))
    levels = []
    for g in groups:
        Q, _ = np.linalg.qr(np.column_stack(g['vs'])); V = complete(Q, pidx)
        res = max(np.linalg.norm(s0.matvec(V[:, j]) - g['E'] * V[:, j]) for j in range(V.shape[1]))
        levels.append(dict(E=g['E'], S=g['S'], V=V, found=len(g['vs']), residual=float(res)))
    np.savez(f, E=[l['E'] for l in levels], S=[l['S'] for l in levels], deg=[l['V'].shape[1] for l in levels], V=np.column_stack([l['V'] for l in levels]))
    return s0, pidx, levels

def lanczos_spectral(s0, psi, m=90):
    """Spectral decomposition of a normalised vector over eigenstates of H from m Lanczos steps (no reorthogonalisation;
    only the lowest, converged Ritz values are used and near-coincident ones are merged)."""
    a = []; b = []; q0 = np.zeros_like(psi); q = psi.copy(); beta = 0.0
    for j in range(m):
        z = s0.matvec(q) - beta * q0; al = q @ z; z -= al * q; a.append(al); beta = np.linalg.norm(z)
        if beta < 1e-10: break
        b.append(beta); q0 = q; q = z / beta
    k = len(a); Tm = np.diag(a) + np.diag(b[:k - 1], 1) + np.diag(b[:k - 1], -1); th, S = la.eigh(Tm); wt = S[0] ** 2
    out = []
    for e, x in zip(th, wt):
        if out and abs(e - out[-1][0]) < 1e-5: out[-1][1] += x
        else: out.append([float(e), float(x)])
    return out[:6]

def ed_params(N):
    """Number of S^z=0 and S^z=1 Lanczos states requested (24 sites: few, ARPACK converges slowly on the dense singlet spectrum)."""
    return {12: (14, 6), 18: (16, 6)}.get(N, (4, 4))

def analyse(name, hexflux=1, sign=-1, seed=None, nS0=None, nS1=None, chunk=20000, variational=None, spectral=True):
    t0 = time.time(); T1, T2 = CL[name]; tor = mf.KTorus(T1, T2); N = tor.N; n = N // 2; nun = N - n; nb = n * nun
    if nS0 is None: nS0 = ed_params(N)[0]
    if nS1 is None: nS1 = ed_params(N)[1]
    if variational is None: variational = N <= 18
    ops = symmetries(tor)
    s0, pidx, levels = exact_low(name, tor, nS0, nS1, lambda st: {nm: perm_index(st, p).astype(np.int32) for nm, p in ops.items()})
    dim = s0.dim; E0 = levels[0]['E']; v = np.column_stack([l['V'] for l in levels]); ntot = v.shape[1]
    off = np.cumsum([0] + [l['V'].shape[1] for l in levels]); lev = lambda arr: [float(np.mean(arr[off[i]:off[i + 1]])) for i in range(len(levels))]
    rec = dict(name=name, ansatz=('hexflux=%d sign=%+d' % (hexflux, sign) if seed is None else 'random:%d sign=%+d' % (seed, sign)),
               N=N, E0=E0, symmetry_ops=sorted(ops), levels=[])
    for l in levels:
        ch = {nm: round(float(sum(l['V'][ix, m] @ l['V'][:, m] for m in range(l['V'].shape[1]))), 5) for nm, ix in pidx.items()}
        rec['levels'].append(dict(E_minus_E0=l['E'] - E0, deg=int(l['V'].shape[1]), S=l['S'], characters=ch))
    x, bidx = bond_signs(tor, hexflux, seed); secs = []
    for (m1, m2) in itertools.product((0, 1), repeat=2):
        e, Phi = orbitals(tor, x, bidx, m1, m2, sign); gap = e[n] - e[n - 1]
        secs.append(dict(sector=[m1, m2], mf_gap=float(gap), mf_E_per_site=float(2 * e[:n].sum() / N), e=e, Phi=Phi, closed=bool(gap > 1e-8),
                         homo=[k for k in range(n) if abs(e[k] - e[n - 1]) < 1e-8], lumo=[l for l in range(nun) if abs(e[n + l] - e[n]) < 1e-8]))
    cl = [s for s in secs if s['closed']]; ns = len(cl); op = [s for s in secs if not s['closed']]
    rec['sectors'] = [dict(sector=s['sector'], mf_gap=s['mf_gap'], mf_E_per_site=s['mf_E_per_site'], closed=s['closed']) for s in secs]
    U0, D0, e0 = site_lists(s0.st, N)
    ncol = 1 + nb
    Gs = np.zeros((ns * ncol, ns * ncol)); Os = np.zeros((ns * ncol, ntot)); Gt = np.zeros((ns * nb, ns * nb)); Ot = np.zeros((ns * nb, ntot))
    vac = np.zeros((ns, dim)); keepX = variational and ns > 0
    if keepX: XS = np.zeros((dim, ns * ncol)); XT = np.zeros((dim, ns * nb))
    # open-shell sectors: all fillings of the degenerate Fermi-level shell (zero-mode manifold)
    zm = []
    for s in op:
        shell = [k for k in range(N) if abs(s['e'][k] - s['e'][n - 1]) < 1e-8]; core = list(range(shell[0])); f = n - len(core)
        combos = [core + list(c) for c in itertools.combinations(shell, f)]
        if len(combos) ** 2 > (4000 if N <= 18 else 400): zm.append(None); continue
        zm.append(dict(s=s, combos=combos, G=np.zeros((len(combos) ** 2,) * 2), O=np.zeros((len(combos) ** 2, ntot)), shell=len(shell), fill=f))
    for a in range(0, dim, chunk):
        Uc = U0[a:a + chunk]; Dc = D0[a:a + chunk]; ec = e0[a:a + chunk]; c = len(ec)
        xs = np.empty((c, ns * ncol)); xt = np.empty((c, ns * nb))
        for q, s in enumerate(cl):
            occ = s['Phi'][:, :n]; un = s['Phi'][:, n:]
            dU, AU = det_adjB(occ[Uc], un[Uc]); dD, AD = det_adjB(occ[Dc], un[Dc])
            up = (AU * (dD * ec)[:, None, None]).reshape(c, nb); dn = (AD * (dU * ec)[:, None, None]).reshape(c, nb)
            xs[:, q * ncol] = ec * dU * dD; xs[:, q * ncol + 1:(q + 1) * ncol] = up + dn; xt[:, q * nb:(q + 1) * nb] = up - dn
            vac[q, a:a + c] = xs[:, q * ncol]
        if ns:
            Gs += xs.T @ xs; Os += xs.T @ v[a:a + c]; Gt += xt.T @ xt; Ot += xt.T @ v[a:a + c]
            if keepX: XS[a:a + c] = xs; XT[a:a + c] = xt
        for z in zm:
            if z is None: continue
            Ph = z['s']['Phi']; du = np.column_stack([np.linalg.det(Ph[:, cb][Uc]) for cb in z['combos']]); dd = np.column_stack([np.linalg.det(Ph[:, cb][Dc]) for cb in z['combos']])
            Z = (du[:, :, None] * dd[:, None, :]).reshape(c, -1) * ec[:, None]; z['G'] += Z.T @ Z; z['O'] += Z.T @ v[a:a + c]
    iv = [q * ncol for q in range(ns)]
    for q, s in enumerate(cl):
        psi = vac[q] / np.linalg.norm(vac[q]); E = float(psi @ s0.matvec(psi)); r = rec['sectors'][secs.index(s)]
        r.update(E_proj_per_site=E / N, E_proj_minus_E0=E - E0, vacuum_S_S1=s0.splus_norm2(psi, n),
                 vacuum_overlap2_levels=[float(((l['V'].T @ psi) ** 2).sum()) for l in levels],
                 vacuum_characters={nm: round(float(psi[ix] @ psi), 5) for nm, ix in pidx.items()}, homo_deg=len(s['homo']), lumo_deg=len(s['lumo']))
        if spectral: r['vacuum_spectral_E_minus_E0_and_weight'] = [[e - E0, x] for e, x in lanczos_spectral(s0, psi)]
        blk = slice(q * ncol, (q + 1) * ncol); tb = slice(q * nb, (q + 1) * nb)
        ws, rs = weights(Gs[blk, blk], Os[blk]); wt, rt = weights(Gt[tb, tb], Ot[tb])
        hl = [k * nun + l for k in s['homo'] for l in s['lumo']]
        whl_t, _ = weights(Gt[tb, tb][np.ix_(hl, hl)], Ot[tb][hl]); hls = [0] + [1 + i for i in hl]
        whl_s, _ = weights(Gs[blk, blk][np.ix_(hls, hls)], Os[blk][hls])
        r.update(weight_levels_vac_plus_singlet_ph=lev(ws), rank_singlet=rs, weight_levels_triplet_ph=lev(wt), rank_triplet=rt,
                 weight_levels_homo_lumo_triplet=lev(whl_t), weight_levels_vac_plus_homo_lumo_singlet=lev(whl_s))
    for z in zm:
        if z is None: continue
        wz, rz = weights(z['G'], z['O']); r = rec['sectors'][secs.index(z['s'])]
        r.update(fermi_shell_degeneracy=z['shell'], fermi_shell_filling_per_spin=z['fill'], zero_mode_states=len(z['combos']) ** 2, zero_mode_rank=rz, weight_levels_zero_mode_manifold=lev(wz))
    dimS0 = comb(N, n) - comb(N, n - 1); dimS1 = comb(N, n - 1) - comb(N, n - 2)
    if ns:
        wv, rv = weights(Gs[np.ix_(iv, iv)], Os[iv]); wsu, rsu = weights(Gs, Os); wtu, rtu = weights(Gt, Ot)
        rec['union'] = dict(n_closed=ns, weight_levels_vacua=lev(wv), rank_vacua=rv,
                            weight_levels_vacua_plus_singlet_ph=lev(wsu), rank_singlet=rsu, dim_S0=dimS0, baseline_singlet=rsu / dimS0,
                            weight_levels_triplet_ph=lev(wtu), rank_triplet=rtu, dim_S1=dimS1, baseline_triplet=rtu / dimS1)
        if variational:
            for key, X, G in (('singlet', XS, Gs), ('triplet', XT, Gt)):
                Tm = span_basis(G); Y = X @ Tm; HY = np.column_stack([s0.matvec(Y[:, j]) for j in range(Y.shape[1])])
                ev = la.eigvalsh((Y.T @ HY + HY.T @ Y) / 2); rec['union']['variational_%s_minus_E0' % key] = [float(z - E0) for z in ev[:6]]
    rec['seconds'] = round(time.time() - t0, 1)
    return rec

def show(rec):
    print('==', rec['name'], rec['ansatz'], 'N=%d' % rec['N'], 'E0=%.6f' % rec['E0'], '(%ss)' % rec.get('seconds'))
    r4 = lambda L: ' '.join('%6.3f' % z for z in L)
    print('  exact levels  E-E0:', r4([l['E_minus_E0'] for l in rec['levels']]))
    print('               S,deg:', ' '.join('  %d,%d ' % (l['S'], l['deg']) for l in rec['levels']))
    for s in rec['sectors']:
        if not s['closed']:
            print('  sector', s['sector'], 'OPEN SHELL: Fermi-level degeneracy', s.get('fermi_shell_degeneracy'), 'filling/spin', s.get('fermi_shell_filling_per_spin'), 'states', s.get('zero_mode_states'), 'rank', s.get('zero_mode_rank'))
            if 'weight_levels_zero_mode_manifold' in s: print('      zero-mode manifold   :', r4(s['weight_levels_zero_mode_manifold']))
            continue
        print('  sector', s['sector'], 'mf gap %.4f  Eproj/N %.5f  Eproj-E0 %.4f  S(S+1) %.1e' % (s['mf_gap'], s['E_proj_per_site'], s['E_proj_minus_E0'], s['vacuum_S_S1']))
        print('      vacuum |<.|level>|^2 :', r4(s['vacuum_overlap2_levels']))
        if 'vacuum_spectral_E_minus_E0_and_weight' in s: print('      vacuum spectral (E-E0: weight):', '  '.join('%.4f: %.3f' % (a, b) for a, b in s['vacuum_spectral_E_minus_E0_and_weight'][:4]))
        print('      vac + singlet p-h    :', r4(s['weight_levels_vac_plus_singlet_ph']), ' rank', s['rank_singlet'])
        print('      triplet p-h          :', r4(s['weight_levels_triplet_ph']), ' rank', s['rank_triplet'])
        print('      HOMO-LUMO triplet    :', r4(s['weight_levels_homo_lumo_triplet']), ' (deg %dx%d)' % (s['homo_deg'], s['lumo_deg']))
    if 'union' in rec:
        u = rec['union']
        print('  UNION vacua            :', r4(u['weight_levels_vacua']), ' rank', u['rank_vacua'])
        print('  UNION vac+singlet p-h  :', r4(u['weight_levels_vacua_plus_singlet_ph']), ' rank %d / dim S=0 %d = %.4f' % (u['rank_singlet'], u['dim_S0'], u['baseline_singlet']))
        print('  UNION triplet p-h      :', r4(u['weight_levels_triplet_ph']), ' rank %d / dim S=1 %d = %.4f' % (u['rank_triplet'], u['dim_S1'], u['baseline_triplet']))
        for key in ('singlet', 'triplet'):
            if 'variational_%s_minus_E0' % key in u: print('  variational %s (E-E0):' % key, r4(u['variational_%s_minus_E0' % key]))
    sys.stdout.flush()

if __name__ == '__main__':
    out = []; args = sys.argv[1:]; outname = args[0]
    for spec in args[1:]:                                    # name[:hexflux:sign] or name:rSEED:sign
        p = spec.split(':'); nm = p[0]; hf = p[1] if len(p) > 1 else '1'; sg = int(p[2]) if len(p) > 2 else -1
        rec = analyse(nm, sign=sg, seed=int(hf[1:])) if hf.startswith('r') else analyse(nm, hexflux=int(hf), sign=sg)
        show(rec); out.append(rec); json.dump(out, open(outname, 'w'), indent=1)
