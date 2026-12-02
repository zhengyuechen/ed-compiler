#!/usr/bin/env python3
"""Work and memory counts for a point-group product in su2ed (design input, no Hamiltonian data).

    python explore/su2ed/pg_count.py A1x A1y A2x A2y S Kname     Kname: G (Gamma) or M (first momentum (pi, 0)-type)

The stored vector keeps one block label (all intermediate spins) per orbit of the little group.  In pair layout c
(spectator part c) the product needs, for every output representative, all input blocks with the same part-c label.
Representatives are chosen per layout so that they use few distinct part-c labels (greedy cover), so the input that
has to be lifted from the stored vector is small.  Printed per layout, as fractions of the momentum-sector dimension D:
  stored  = elements of the representative blocks (what is kept, = output volume of the product),
  lifted  = elements of all blocks whose part-c label is used by a representative (input volume of the product),
  labels  = distinct part-c labels used / all part-c labels.
Also the orbit-size histogram and the share of stored elements in blocks with a nontrivial stabiliser."""
import sys, os, json, time
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import su2ed_pg as PGm

a = sys.argv[1:]
A1, A2, St, Kname = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5]
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St)
P = E0.part
if Kname == 'G':
    K = P.zero
else:
    K = next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)      # first M point (2K = 0, K != 0)
E = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P) if K != P.zero else E0
PG = PGm.PointGroup(E, log=lambda *x: None)
G = PG.little
size = {}
for lab, sh, _ in E.blocks:
    b = lab[:3]
    size[b] = size.get(b, 0) + int(np.prod(sh))
D = sum(size.values())
orbits, seen = [], set()
for b in sorted(size):
    if b in seen:
        continue
    imgs = sorted({PG.image(g, b) for g in G})
    stab = sum(1 for g in G if PG.image(g, b) == b)
    seen.update(imgs)
    orbits.append((imgs, stab))
stored_any = sum(size[o[0][0]] for o in orbits)
nontriv = sum(size[o[0][0]] for o in orbits if o[1] > 1)
hist = defaultdict(int)
for o in orbits:
    hist[len(o[0])] += 1
out = dict(cluster=[A1, A2], S=St, K=Kname, kvec=[float(v) for v in P.ks[K]], little_group=G, order=len(G), D=D,
           orbits=len(orbits), orbit_sizes=dict(sorted(hist.items())), stored_over_D=stored_any / D,
           stabilised_share_of_stored=nontriv / stored_any, layouts={})
for c in range(3):
    # part-c label of every block, volume per part-c label
    vol = defaultdict(int)
    for b, s in size.items():
        vol[b[c]] += s
    # greedy cover: repeatedly take the label that covers the most uncovered orbits (ties: smaller volume)
    cover = defaultdict(set)
    for oi, (imgs, _) in enumerate(orbits):
        for b in imgs:
            cover[b[c]].add(oi)
    left, used, rep = set(range(len(orbits))), [], {}
    while left:
        lab = max(cover, key=lambda l: (len(cover[l] & left), -vol[l]))
        for oi in cover[lab] & left:
            rep[oi] = next(b for b in orbits[oi][0] if b[c] == lab)
        left -= cover[lab]; used.append(lab)
    stored = sum(size[rep[oi]] for oi in range(len(orbits)))
    lifted = sum(vol[l] for l in used)
    out['layouts'][c] = dict(stored=stored / D, lifted=lifted / D, labels=f'{len(used)}/{len(vol)}')
out['seconds'] = time.time() - t0
print(json.dumps(out), flush=True)
