"""Paired same-card timing of 1slab against 1slabsplit (criteria fixed before the run):
energy, final true residual and product count equal to the reference; the three slab segments of every split run add up
to its slab total (< 1e-6 s); median over the pairs of |slab(split) - slab(1slab)| / slab(1slab) <= 1 %.

    pair_assess.py REF.json RUNDIR      (RUNDIR holds pair<k>_<1slab|1slabsplit>.json and .log from yc8_pair.sbatch)"""
import json, sys, re, statistics
from pathlib import Path
from assess_split import assess

ref = json.loads(Path(sys.argv[1]).read_text()); d = Path(sys.argv[2]); rs = ref['summary']
def wall(p):
    m = re.search(r'^real ([0-9.]+)', p.with_suffix('.log').read_text(), re.M); return float(m.group(1)) if m else None
runs = {}; checks = {}
for p in sorted(d.glob('pair[0-9]_*.json')):
    r = json.loads(p.read_text()); s = r['summary']; k = p.stem
    traj = [(a['E'], a['products']) for a in r['sweeps']] == [(a['E'], a['products']) for a in ref['sweeps']]
    c = dict(energy=s['E'] == rs['E'], true_residual=s['true_residual_final'] == rs['true_residual_final'],
             products=s['products'] == rs['products'], trajectory=traj)
    if s['which'] == '1slabsplit':
        tot = sum(row['seconds'][x] for row in r['slab_split'] for x in ('slab_sl', 'slab_sr', 'slab_hr'))
        c['split_reconciliation'] = abs(tot - s['seconds_by_part']['slab']) < 1e-6
    checks[k] = c; runs[k] = dict(which=s['which'], slab=s['seconds_by_part']['slab'], run=s['run_seconds'], wall=wall(p), order=None)
pairs = []
for i in sorted({int(k[4]) for k in runs}):
    a, b = runs[f'pair{i}_1slab'], runs[f'pair{i}_1slabsplit']
    order = json.loads((d / f'pair{i}.order').read_text()) if (d / f'pair{i}.order').exists() else None
    pairs.append(dict(pair=i, order=order, slab_1slab=a['slab'], slab_split=b['slab'], diff=b['slab'] - a['slab'], rel=(b['slab'] - a['slab'])/a['slab'],
                      run_1slab=a['run'], run_split=b['run'], wall_1slab=a['wall'], wall_split=b['wall']))
med = statistics.median(abs(p['rel']) for p in pairs)
crit = dict(all_runs_match_reference=all(all(c.values()) for c in checks.values()), median_abs_rel_le_1pct=med <= 0.01)
hot = [assess(ref, json.loads((d / f'pair{p["pair"]}_1slabsplit.json').read_text())) for p in pairs]
layers = {L: {side: dict(seconds=statistics.mean(h['ring_layers'][L][side]['seconds'] for h in hot),
                         seconds_per_output=statistics.mean(h['ring_layers'][L][side]['seconds_per_output'] for h in hot),
                         ratio_to_traffic_model=statistics.mean(h['ring_layers'][L][side]['ratio_to_traffic_model'] for h in hot),
                         outputs=hot[0]['ring_layers'][L][side]['outputs'])
              for side in ('slab_sl', 'slab_sr')} | dict(calls=hot[0]['ring_layers'][L]['calls']) for L in ('2', '4', '6')}
out = dict(reference=sys.argv[1], criteria=crit, passed=all(crit.values()), median_abs_rel=med, pairs=pairs, checks=checks,
           hotspots=dict(ring_fraction=[h['ring_fraction'] for h in hot], slab_split_seconds=[h['slab_split_seconds'] for h in hot], layers_mean_over_split_runs=layers))
print(json.dumps(out, indent=2))
