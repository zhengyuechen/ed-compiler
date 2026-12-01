#!/usr/bin/env python3
"""Per-product table and timeline of a seg_dist.py run (analysis only; runs anywhere on the fetched JSON).

    seg_dist_analyze.py OUT.json [one_card_seg.json] [plot=timeline.png] [product=1]

For each measured product (warm-up excluded) and each rank: compute seconds by piece, waits by link call, and the rest of
apply; across ranks: time when both cards compute, only one, or neither, and which pieces run while the other card waits
(the serial parts).  Averages over the products are printed and written to OUT.json.analysis.json."""
import sys, json
from collections import defaultdict


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def length(iv):
    return sum(b-a for a, b in iv)


def intersect(A, B):
    out = []; i = j = 0
    while i < len(A) and j < len(B):
        a, b = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if a < b:
            out.append([a, b])
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(A, B):                                                   # A minus B, both unions
    out = []
    for a, b in A:
        cur = a
        for c, d in B:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append([cur, c])
            cur = max(cur, d)
        if cur < b:
            out.append([cur, b])
    return out


def group(name):
    if name.startswith('step:'):
        return name[5:].split('[')[0] + '[' + name.split('[')[1]
    return name


def main():
    f0 = sys.argv[1]; kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a); pos = [a for a in sys.argv[2:] if '=' not in a]
    runs = [json.load(open(f0)), json.load(open(f0 + '.rank1'))]
    prods = sorted({e['p'] for e in runs[0]['events'] if e['p'] >= 1})
    acc = defaultdict(float); n = len(prods); serial = defaultdict(float); rows = []
    for p in prods:
        comp = {}; wait = {}; span = {}; pieces = {}
        for r, run in enumerate(runs):
            E = [e for e in run['events'] if e['p'] == p]
            span[r] = next((e['t0'], e['t1']) for e in E if e['name'] == 'apply')
            W = union([[e['t0'], e['t1']] for e in E if e['kind'] == 'wait'])
            C = [e for e in E if e['kind'] == 'compute']
            ex = defaultdict(float); cint = []
            for e in C:                                               # exclusive compute: an 'advance' contains reductions
                iv = subtract([[e['t0'], e['t1']]], W) if e['name'] == 'advance' else [[e['t0'], e['t1']]]
                ex[group(e['name'])] += length(iv); cint += [(a, b, group(e['name'])) for a, b in iv]
            comp[r] = union([[a, b] for a, b, _ in cint]); wait[r] = W; pieces[r] = cint
            tot = span[r][1]-span[r][0]
            row = dict(product=p, rank=r, apply=tot, compute=length(comp[r]), wait=length(W), other=tot-length(comp[r])-length(subtract(W, comp[r])),
                       pieces=dict(ex), waits={k: length(union([[e['t0'], e['t1']] for e in E if e['name'] == k])) for k in ('send', 'recv', 'reduce', 'barrier')})
            rows.append(row)
            for k, v in ex.items():
                acc[f'r{r}:{k}'] += v/n
            for k in ('apply', 'compute', 'wait', 'other'):
                acc[f'r{r}:{k}'] += row[k]/n
            for k, v in row['waits'].items():
                acc[f'r{r}:wait:{k}'] += v/n
        t0 = min(s[0] for s in span.values()); t1 = max(s[1] for s in span.values())
        both = intersect(comp[0], comp[1]); only0 = subtract(comp[0], comp[1]); only1 = subtract(comp[1], comp[0])
        acc['wall'] += (t1-t0)/n; acc['both_compute'] += length(both)/n; acc['only_rank0'] += length(only0)/n; acc['only_rank1'] += length(only1)/n
        acc['neither'] += ((t1-t0)-length(union(comp[0]+comp[1])))/n
        for r, only in ((0, only0), (1, only1)):                      # what runs while the other card waits
            for a, b, name in pieces[r]:
                serial[f'r{r}:{name}'] += length(intersect([[a, b]], only))/n
        envs = [next(((e['t0'], e['t1']) for e in run['events'] if e['p'] == p and e['name'] == 'envs'), None) for run in runs]
        if all(envs):
            acc['envs_phase'] += (max(e[1] for e in envs)-min(e[0] for e in envs))/n
    res = dict(products=prods, mean=dict(acc), serial_parts=dict(sorted(serial.items(), key=lambda t: -t[1])), rows=rows,
               offset=runs[1]['clock_offset'], round_trip=runs[1]['ping_round_trip'], backend=runs[0].get('backend'))
    if pos:
        one = json.load(open(pos[0])); res['one_card'] = dict(mean_seconds=one['mean_seconds'], groups=one['groups'], mean_exclusive=one['mean_exclusive'])
    json.dump(res, open(f0 + '.analysis.json', 'w'), indent=1)
    W = acc['wall']
    print(f"backend {res['backend']}; clock offset rank1-rank0 {res['offset']:.6f} s (round trip {res['round_trip']}); products {prods}")
    print(f"wall per product {W:.3f} s (one card: {res.get('one_card', {}).get('mean_seconds', float('nan')):.3f} s); environment phase {acc['envs_phase']:.3f} s")
    print(f"both cards computing {acc['both_compute']:.3f} s ({100*acc['both_compute']/W:.1f}%), only rank 0 {acc['only_rank0']:.3f} s, only rank 1 {acc['only_rank1']:.3f} s, neither {acc['neither']:.3f} s")
    for r in (0, 1):
        print(f"rank {r}: apply {acc[f'r{r}:apply']:.3f} s = compute {acc[f'r{r}:compute']:.3f} + wait {acc[f'r{r}:wait']:.3f} + other {acc[f'r{r}:other']:.3f}; waits "
              + ', '.join(f"{k} {acc[f'r{r}:wait:{k}']:.3f}" for k in ('send', 'recv', 'reduce', 'barrier')))
        for k, v in sorted(((k.split(':', 1)[1], v) for k, v in acc.items() if k.startswith(f'r{r}:') and k.split(':', 1)[1] not in ('apply', 'compute', 'wait', 'other') and not k.split(':', 1)[1].startswith('wait:')), key=lambda t: -t[1]):
            print(f"    {k:28s} {v:7.3f} s   serial {serial.get(f'r{r}:{k}', 0):6.3f} s")
    if kw.get('plot'):
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        p = int(kw.get('product', prods[0])); fig, ax = plt.subplots(figsize=(14, 3.2)); colors = {}
        cmap = plt.get_cmap('tab20'); base = min(e['t0'] for run in runs for e in run['events'] if e['p'] == p and e['name'] == 'apply')
        for r, run in enumerate(runs):
            for e in run['events']:
                if e['p'] != p or e['kind'] not in ('compute', 'wait'):
                    continue
                nm = 'wait' if e['kind'] == 'wait' else group(e['name']).split('[')[0]
                c = (0.85, 0.85, 0.85) if nm == 'wait' else colors.setdefault(nm, cmap(len(colors) % 20))
                ax.barh(1-r, e['t1']-e['t0'], left=e['t0']-base, height=0.8 if nm != 'wait' else 0.35, color=c, edgecolor='none', label=nm)
        h, l = ax.get_legend_handles_labels(); seen = {}
        for hh, ll in zip(h, l):
            seen.setdefault(ll, hh)
        ax.legend(seen.values(), seen.keys(), ncol=6, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.25), frameon=False)
        ax.set_yticks([1, 0]); ax.set_yticklabels(['card 0 (layer 0)', 'card 1 (layer 1)']); ax.set_xlabel('seconds into the product')
        fig.tight_layout(); fig.savefig(kw['plot'], dpi=150)


if __name__ == '__main__':
    main()
