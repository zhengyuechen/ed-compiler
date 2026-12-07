#!/usr/bin/env python3
"""Counts for a distributed su2ed product (no GPU): owner of a block = the card of its spectator-part label (S_c, k_c),
so that every GEMM of the bond pair (a, b) with spectator c is local in layout L_c.  For each cluster, total spin and
card count: dimension, blocks, largest block, load balance of the three layouts (greedy over the labels), and the
fraction of the vector a transpose L_1 -> L_c moves (the home layout is L_1; pairs (0,1) and (1,2) need L_2 and L_0).

    python explore/su2ed/count_dist.py 36d 42b 48 [--S 0,1] [--cards 2,4,8]"""
import sys, time, itertools
import numpy as np
import su2ed_proto as S
import edc.lattice.clusters as L

CL = {'36d': ((2, 2), (-2, 4)), '42b': ((2, 3), (-4, 1)), '48': ((4, 0), (0, 4))}


def blocks(P, K, tS):
    out = []
    for t1, t2, t3 in itertools.product(P.tS, repeat=3):
        for t12 in S.couplings(t1, t2, t3, tS):
            for k1 in range(P.nk):
                for k2 in range(P.nk):
                    k3 = P.add[K, P.neg[P.add[k1, k2]]]
                    sh = tuple(P.kslice[t][k].stop - P.kslice[t][k].start for t, k in ((t1, k1), (t2, k2), (t3, k3)))
                    if min(sh) == 0:
                        continue
                    out.append((((t1, k1), (t2, k2), (t3, k3)), sh[0] * sh[1] * sh[2]))
    return out


def greedy(weights, p):
    load = np.zeros(p); own = {}
    for lab, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        g = int(np.argmin(load)); own[lab] = g; load[g] += w
    return own, load


def main():
    names = [a for a in sys.argv[1:] if not a.startswith('--')]
    Ss = [0, 1]; cards = [2, 4, 8]
    for i, a in enumerate(sys.argv):
        if a == '--S':
            Ss = [int(x) for x in sys.argv[i + 1].split(',')]
        if a == '--cards':
            cards = [int(x) for x in sys.argv[i + 1].split(',')]
    for nm in names:
        A1, A2 = CL[nm]
        t0 = time.time()
        cl = L.LatticeCluster('kagome', A1, A2)
        cells = [cl.cell_of[c] for c in range(cl.Nc)]
        P = S.Part(cells, lambda x, y: cl.cells[cl.red(x, y)], cl.momenta(), real=True)
        print(f'== kagome {nm}: N = {cl.N}, part of {P.n} cells, {P.nk} momenta, part set-up {time.time() - t0:.1f} s', flush=True)
        for St in Ss:
            bl = blocks(P, P.zero, 2 * St)
            dim = sum(w for _, w in bl)
            print(f'  S = {St}, K = Gamma: dim {dim:,} ({dim * 8 / 1e9:.2f} GB per FP64 vector), blocks {len(bl):,}, '
                  f'largest block {max(w for _, w in bl):,}', flush=True)
            for p in cards:
                owns, bal = [], []
                for c in range(3):
                    wt = {}
                    for lab, w in bl:
                        wt[lab[c]] = wt.get(lab[c], 0) + w
                    own, load = greedy(wt, p)
                    owns.append(own); bal.append(load.min() / load.max())
                moved = []
                for c in (2, 0):
                    mv = sum(w for lab, w in bl if owns[1][lab[1]] != owns[c][lab[c]])
                    moved.append(mv / dim)
                print(f'    {p} cards: balance L0/L1/L2 {bal[0]:.3f}/{bal[1]:.3f}/{bal[2]:.3f}, transpose moves {moved[0]:.3f} (L2), '
                      f'{moved[1]:.3f} (L0) of the vector; per product per card about '
                      f'{2 * sum(moved) * dim * 8 / p / 1e9:.2f} GB sent', flush=True)


if __name__ == '__main__':
    main()
