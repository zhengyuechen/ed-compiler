#!/usr/bin/env python3
"""Kagome YC cylinders with ring ends whose rows of bonds carry their own couplings (kagome gap stage 4).

    lattice(Lx, c, row)            ed.kagome_cylinder(Lx, c) with the coupling of every row of bonds = row(kind, ring):
                                   kind 'ring' (the 2c bonds inside ring `ring`), 'out' (the 2c bonds between ring `ring`
                                   and the c-spin layer after it), 'in' (between ring `ring` and the c-spin layer before it)
    end_rows(Lx, end, endL)        the rows of stage 4: 1 + end on the end block of BOTH ends, plus endL on the LEFT block only

The left end block B_L = the 4c bonds of layers 0 and 1 (ring 0 and the row 'out' of ring 0): a set of exchange bonds
invariant under the translation around the cylinder, so it keeps S_z and the momentum K.  The right end block B_R (ring
Lx-1 and its row 'in') is its image under the end exchange.  H(end, endL) = H0 + end (B_L + B_R) + endL B_L.
With endL != 0 the end exchange is no longer a symmetry of H."""
from fractions import Fraction
import edc.dmrg.layer as ed


def lattice(Lx, c, row=lambda kind, ring: 1.0):
    layers = []; bonds = []
    for j in range(Lx):
        lr = len(layers); layers.append([Fraction(n, 2) for n in range(2*c)])
        bonds += [(lr, n, lr, (n+1) % (2*c), row('ring', j)) for n in range(2*c)]
        if j+1 < Lx:
            off = Fraction(1, 4) if j % 2 == 0 else Fraction(3, 4); layers.append([i+off for i in range(c)])
            for i in range(c):
                for dy in (Fraction(-1, 4), Fraction(1, 4)):
                    n = int(((i+off+dy) % c)*2); bonds.append((lr, n, lr+1, i, row('out', j))); bonds.append((lr+1, i, lr+2, n, row('in', j+1)))
    return ed.Lattice(c, layers, bonds, Fraction(1, 2), f'kagome cylinder YC{2*c}, {Lx} rings')


def end_rows(Lx, end=0.0, endL=0.0):
    def row(kind, ring):
        left = ring == 0 and kind in ('ring', 'out'); right = ring == Lx-1 and kind in ('ring', 'in')
        return 1.0 + (end if (left or right) else 0.0) + (endL if left else 0.0)
    return row


def window(layer_sizes, values, nspins):
    """Sum of `values` over the central layers that hold `nspins` spins (grown symmetrically from the middle layer);
    returns (sum, number of spins in the window, first layer, last layer)."""
    n = len(layer_sizes); mid = n//2; lo = hi = mid; tot = layer_sizes[mid]
    while tot < nspins and lo > 0:
        lo -= 1; hi += 1; tot += layer_sizes[lo] + layer_sizes[hi]
    return float(sum(values[lo:hi+1])), int(tot), lo, hi
