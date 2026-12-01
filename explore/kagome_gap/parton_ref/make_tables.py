"""Collect the JSON outputs of gutz2.py / monopole.py into the markdown tables used in the report."""
import json, sys, os, glob

def load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)): out += json.load(open(f))
    return out

def iT(r): return next(i for i, l in enumerate(r['levels']) if l['S'] == 1)

def t_vacuum(recs):
    print('| Cluster | N | $\\Delta_t$ (degeneracy) | Closed-shell sectors: $\\Delta_{MF}$, $E_{proj}/N$, $E_{proj}-E_0$ | Vacuum vs ED ground state $|\\langle\\cdot|\\cdot\\rangle|^2$ | Ground-state weight in the span of the sector vacua | ED levels with the largest vacuum weight ($E-E_0$: weight) |')
    print('|---|---|---|---|---|---|---|')
    for r in recs:
        lv = r['levels']; k = iT(r); u = r['union']; cl = [s for s in r['sectors'] if s['closed']]
        groups = {}
        for s in cl: groups.setdefault((round(s['mf_gap'], 4), round(s['E_proj_per_site'], 4), round(s['E_proj_minus_E0'], 3), round(s['vacuum_overlap2_levels'][0], 3)), []).append(s['sector'])
        sec = '; '.join('%d sectors: %.3f, %.4f, %.3f' % (len(v), g[0], g[1], g[2]) for g, v in groups.items())
        ov = '; '.join('%.3f' % g[3] for g in groups)
        best = sorted([(w, lv[i]['E_minus_E0']) for i, w in enumerate(u['weight_levels_vacua']) if lv[i]['S'] == 0], reverse=True)[:2]
        print('| %s | %d | %.4f (%d) | %s | %s | %.3f | %s |' % (r['name'], r['N'], lv[k]['E_minus_E0'], lv[k]['deg'], sec, ov, u['weight_levels_vacua'][0], '; '.join('%.3f: %.3f' % (e, w) for w, e in best)))

def t_triplet(recs):
    print('| Cluster | Lowest triplet level | Single-sector HOMO→LUMO weight (per sector) | Single-sector all particle–hole (rank 81/144) | Union of the four sectors (rank / dim S=1) | Variational $E_t-E_0$ in the union |')
    print('|---|---|---|---|---|---|')
    for r in recs:
        lv = r['levels']; k = iT(r); u = r['union']; cl = [s for s in r['sectors'] if s['closed']]
        hl = sorted(set(round(s['weight_levels_homo_lumo_triplet'][k], 3) for s in cl)); ph = sorted(set(round(s['weight_levels_triplet_ph'][k], 3) for s in cl))
        var = u.get('variational_triplet_minus_E0', [None])[0]
        print('| %s | %.4f | %s | %s | %.3f (%d / %d = %.2g) | %s |' % (r['name'], lv[k]['E_minus_E0'], ', '.join('%.3f' % x for x in hl), ', '.join('%.3f' % x for x in ph),
              u['weight_levels_triplet_ph'][k], u['rank_triplet'], u['dim_S1'], u['baseline_triplet'], '—' if var is None else '%.3f' % var))

def t_null(recs):
    print('| Cluster | Ansatz | Closed-shell sectors | $E_{proj}/N$ | Ground state in the span of the vacua | Ground state in the union of vacua + singlet particle–hole (rank) | Lowest triplet in the union of triplet particle–hole (rank) |')
    print('|---|---|---|---|---|---|---|')
    for r in recs:
        if 'union' not in r: print('| %s | %s | 0 | — | — | — | — |' % (r['name'], r['ansatz'])); continue
        k = iT(r); u = r['union']; cl = [s for s in r['sectors'] if s['closed']]
        print('| %s | %s | %d | %.4f…%.4f | %.3f | %.3f (%d) | %.3f (%d) |' % (r['name'], r['ansatz'], u['n_closed'], min(s['E_proj_per_site'] for s in cl), max(s['E_proj_per_site'] for s in cl),
              u['weight_levels_vacua'][0], u['weight_levels_vacua_plus_singlet_ph'][0], u['rank_singlet'], u['weight_levels_triplet_ph'][k], u['rank_triplet']))

def t_manifold(recs):
    print('| Cluster | Ansatz | Construction | Rank (S=0 / S=1) | $W$(ground state) | $W$(lowest triplet) | First filling only: rank, $W$(ground state) |')
    print('|---|---|---|---|---|---|---|')
    for r in recs:
        k = iT(r); lv = r['levels']; f = r['first_filling_only']
        kind = 'random bond signs %s' % r['null_seed'] if r['null_seed'] is not None else ('Dirac' if r['hexflux'] else 'uniform')
        cons = ('U(1) holonomy %dx%d grid vacua' % (r['holo'], r['holo'])) if r.get('holo') else ('$\\Phi=%d\\cdot2\\pi$ fermion pairs' % r['nflux'] + (' (four sectors)' if len(r['sectors']) > 1 else ''))
        rb = r.get('rank_by_spin') or {}
        print('| %s | %s | %s | %d (%s / %s) | %.3f | %.3f | %d, %.3f |' % (r['name'], kind, cons, r['rank'], rb.get('0', '—'), rb.get('1', '—'), lv[0]['weight'], lv[k]['weight'], f['rank'], f['weights'][0]))

if __name__ == '__main__':
    what = sys.argv[1]; recs = load(sys.argv[2]) if len(sys.argv) == 3 else sum((load(p) for p in sys.argv[2:]), [])
    {'vacuum': t_vacuum, 'triplet': t_triplet, 'null': t_null, 'manifold': t_manifold}[what](recs)
