#!/usr/bin/env python3
"""Cost estimate of the two candidate multi-GPU schemes from a one-card record (rsp_run.py serial JSON).

    cost_model.py serial.json [bounds=b1,b2,...] [bw=123.9]

(b) term split: every rank owns 1/p of the coupling terms of both bonds (S^L, S^R slabs and the stacked products
    GL S^L, S^R GR); LH M, U RH, the layer Hamiltonian, the layout changes and the Lanczos work stay whole (replicated),
    and every product ends with an all-reduce of the n numbers of the result (ring all-reduce: 2 (p-1)/p 8n bytes per
    card at bw GB/s; same-node NCCL 123.9 GB/s per direction measured, BENCHMARK.md, a test run).  Moves and
    environments unchanged.  Split fraction f of the product = (slab + stacked share of gemm) / product time, from the
    device profile of the run (gemm counted fully as stacked: an upper bound for f).
(a) real space: per sweep the time of the slowest block (its solves and moves, from the record of the closing sweeps)
    plus one boundary step on the critical path (estimate: one move of layer b-1, one solve and one split of layer b)."""
import sys, json
import numpy as np
d = json.load(open(sys.argv[1])); opts = dict(a.split('=', 1) for a in sys.argv[2:]); bw = float(opts.get('bw', 123.9))*1e9
S = d['solves']; Mv = d['moves']; pr = d['prof']; rows = d['rows']; n_layers = d['layers']
last = rows[-1]['sweep']; close = [s for s in S if s['sweep'] == last]; mclose = [m for m in Mv if m['sweep'] == last]
prod_parts = {k: pr.get(k, 0.0) for k in ('slab', 'gemm', 'layout', 'copy', 'lanczos', 'upload', 'lut_build')}
tprod = sum(prod_parts.values()); f = (prod_parts['slab'] + prod_parts['gemm'])/tprod
print(f"device profile over the run: {', '.join(f'{k} {v:.1f}' for k, v in prod_parts.items())} s; split fraction f <= {f:.2f}")
tot = rows[-1]['t']; solve_t = sum(s['t1']-s['t0'] for s in S); move_t = sum(m['t1']-m['t0'] for m in Mv)
print(f"run {tot:.1f} s: solves {solve_t:.1f} s ({100*solve_t/tot:.0f} %), moves incl. environments {move_t:.1f} s ({100*move_t/tot:.0f} %)")
print(f"closing sweep {last}: {rows[-1]['seconds']:.1f} s")
per = {}
for s in close:
    q = per.setdefault(s['layer'], dict(n=s['n'], t=0.0, prod=0, solves=0)); q['t'] += s['t1']-s['t0']; q['prod'] += s['products']; q['solves'] += 1
for m in mclose:
    per[m['layer']]['t'] += m['t1']-m['t0']
print('layer  n          products  s/product  solve+move s')
for r in sorted(per):
    q = per[r]; print(f"{r:5d}  {q['n']:10d} {q['prod']:6d}  {1e3*(q['t']/max(q['prod'],1)):8.2f} ms  {q['t']:8.2f}")
big = max(per, key=lambda r: per[r]['n']); q = per[big]; n = q['n']; tp = sum(s['t1']-s['t0'] for s in close if s['layer'] == big)/q['prod']
print(f"\n(b) term split, largest layer {big}: n = {n}, product + Lanczos step {1e3*tp:.1f} ms (closing sweep)")
for p in (2, 4):
    ar = 2*(p-1)/p*8*n/bw; t = tp*(1-f) + tp*f/p + ar
    sw = sum(per[r]['t'] for r in per); sv = sum(s['t1']-s['t0'] for s in close)
    tsw = (sw - sv) + sv*((1-f) + f/p) + ar*sum(per[r]['prod']*per[r]['n']/n for r in per)
    print(f"  p={p}: all-reduce {1e3*ar:.1f} ms per product of the largest layer; product {1e3*tp:.1f} -> {1e3*t:.1f} ms ({tp/t:.2f}x); "
          f"closing sweep {sw:.1f} -> {tsw:.1f} s ({sw/tsw:.2f}x)")
bounds = [0] + [int(x) for x in opts['bounds'].split(',')] + [n_layers] if 'bounds' in opts else None
if bounds:
    sw = sum(per[r]['t'] for r in per); seg = [sum(per[r]['t'] for r in per if bounds[k] <= r < bounds[k+1]) for k in range(len(bounds)-1)]
    step = [per[b-1]['t']/max(per[b-1]['solves'], 1) + per[b]['t'] for b in bounds[1:-1]]
    t = max(seg) + max(step)*(2 if len(bounds) > 3 else 1)
    print(f"(a) real space, bounds {bounds}: blocks {', '.join(f'{x:.1f}' for x in seg)} s, boundary step <= {max(step):.1f} s; "
          f"closing sweep {sw:.1f} -> {t:.1f} s ({sw/t:.2f}x) before any change in the number of sweeps")
