#!/usr/bin/env python3
"""Count before code: what a three-layout product would cost on EVERY symmetry block of a kagome cluster, also
where point operations exchange the sublattices, and with J2 -- against the recorded times of the thermodynamics runs.

Generalisation counted here.  The group G of a block permutes the three sublattices.  For one spectator sublattice S per
G-orbit of sublattices, with K_S its set-stabiliser:   H psi = sum_S sum_{c in G/K_S} chi(c)^* U(c) (H_S psi),
H_S = the bonds that leave S untouched.  So only the layouts of the orbit representatives are needed: entries
(pair words; S-word canonical under K_S), one streaming pair operator each, and |G/K_S| gathers per compact row to fold.
Per block this script counts the layout entries exactly and predicts one product from the rates measured for the
existing three-layout product on one H100 (explore/layout3: 36 sites, 3 x 4 cells, real, J1):
    expand 8.1e-11 s per layout entry (2.7e-11 x 3), pair operator 1.35e-12 s per entry and bond, fold 2.2e-11 s per gather.
Complex blocks: pair operator x 2 (bytes), gathers x 1.5 (assumed).
Usage: count.py A1x,A1y,A2x,A2y [records.jsonl ...]"""
import sys, os, json, math, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_hubbard_sym as hs

R_EXPAND, R_PAIR, R_FOLD = 0.0216/(3*266958930), 0.0259/(3*266958930*24), 0.0124/(3*189090447)


def layout_count(cl, perms, flip, nup):
    """For the group (perms, optional spin flip): spectator orbit representatives S, |G/K_S|, layout entries."""
    N, Nc = cl.N, cl.Nc; perms = np.array(perms)
    pi = np.array([[perms[g][S*Nc]//Nc for S in range(3)] for g in range(len(perms))])       # sublattice permutation of g
    assert all((perms[g][S*Nc:(S+1)*Nc]//Nc == pi[g, S]).all() for g in range(len(perms)) for S in range(3))
    words = np.arange(1 << Nc, dtype=np.int64); pc = np.zeros(1 << Nc, np.int64)
    for c in range(Nc):
        pc += (words >> c) & 1
    seen, out = set(), []
    for S in range(3):
        if S in seen:
            continue
        orbit = set(pi[:, S].tolist()); seen |= orbit
        K = [g for g in range(len(perms)) if pi[g, S] == S]
        best = words.copy()
        for g in K:
            img = np.zeros(1 << Nc, np.int64)
            for c in range(Nc):
                img |= ((words >> c) & 1) << (perms[g][S*Nc+c]-S*Nc)
            best = np.minimum(best, img)
            if flip:
                best = np.minimum(best, img ^ ((1 << Nc)-1))
        reps = np.unique(best); nq = np.bincount(pc[reps], minlength=Nc+1)
        E = sum(int(nq[q])*math.comb(2*Nc, nup-q) for q in range(Nc+1) if 0 <= nup-q <= 2*Nc)
        out.append(dict(S=S, orbit=len(orbit), K=len(K)*(2 if flip else 1), entries=E))
    return out


if __name__ == '__main__':
    v = [int(t) for t in sys.argv[1].split(',')]; cl = L.LatticeCluster('kagome', (v[0], v[1]), (v[2], v[3])); N = cl.N
    nb1, nb2 = len(cl.bonds(1)), len(cl.bonds(2))
    recs = {}
    for f in sys.argv[2:]:
        for l in open(f):
            if l.strip():
                r = json.loads(l); recs[(os.path.basename(f).split('_')[1], r['nup'], r['block'])] = r
    tags = sorted({k[0] for k in recs})
    tot = {t: dict(rec=0.0, pred=0.0, rec_fly=0.0, pred_fly=0.0) for t in tags}
    print(f'{N} sites, bonds J1 {nb1}, J2 {nb2}')
    for nup in range(N//2, N+1):
        secs = hs.sectors(cl, nup, N-nup)
        for b, (k, ir, fl, allowed, mult) in enumerate(secs):
            perms, chars, ops = cl.group(k, ir, allowed=allowed)
            real = max(abs(complex(c).imag) for c in chars) < 1e-9
            lay = layout_count(cl, perms, fl != 0, nup)
            for t in tags:
                r = recs.get((t, nup, b))
                if r is None or 'apply_seconds' not in r or r.get('R', 0) == 0 or r['dim'] < 20000:
                    continue
                dim = r['dim']; nb = (nb1 + (nb2 if len(r['J']) > 1 and r['J'][1] else 0))//3
                cx_pair, cx_g = (1.0, 1.0) if real else (2.0, 1.5)
                pred = sum(l['entries']*(R_EXPAND*cx_g + R_PAIR*nb*cx_pair) + l['orbit']*dim*R_FOLD*cx_g for l in lay)
                rec = r['apply_seconds']/(r['R']*r['NL'])
                w = r['R']*r['NL']
                tot[t]['rec'] += rec*w; tot[t]['pred'] += pred*w
                if not r['stored']:
                    tot[t]['rec_fly'] += rec*w; tot[t]['pred_fly'] += pred*w
                if dim > 1.5e8 and t == tags[-1]:
                    E = sum(l['entries'] for l in lay)
                    print(f'  nup {nup} block {b:2d} {ir:>3} flip {fl:2d} mult {mult} {"real" if real else "cplx"} dim {dim:>11,d}  layouts '
                          + ' + '.join(f"{l['entries']/dim:.2f}(x{l['orbit']})" for l in lay) + f' = {E/dim:.2f} dim;  '
                          f'recorded {rec:.3f} s ({"stored" if r["stored"] else "on the fly"}), predicted {pred:.3f} s, ratio {rec/pred:.2f}')
    for t in tags:
        T = tot[t]
        print(f'{t}: recorded products {T["rec"]:.0f} s, predicted {T["pred"]:.0f} s (ratio {T["rec"]/T["pred"]:.2f}); '
              f'on-the-fly blocks only: recorded {T["rec_fly"]:.0f} s, predicted {T["pred_fly"]:.0f} s (ratio {T["rec_fly"]/max(T["pred_fly"],1e-9):.2f})')
