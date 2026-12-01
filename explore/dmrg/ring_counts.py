#!/usr/bin/env python3
"""Rings as supersites of an MPS along a cylinder: how many ring states per (S_z, k) and per (S, k), and a flop model.
(first count.)  A ring of L spins 1/2 has 2^L states; with S_z = M and momentum k around the ring there are
n(M, k) of them (Burnside count), and n(S, k) = n(M = S, k) - n(M = S + 1, k) multiplets of total spin S.

Flop model, per ring and per application of the effective Hamiltonian, nearest-ring couplings, equal bond dimension D:
  snake MPS, S_z on the bonds      : L sites x about 3L operator strings x 2 multiplies x 2 local states  = 12 L^2 D^3-units
  ring supersite, (S_z, k) on bonds: 2 sides x 3L ring operators x 2^L local states x 1 multiply / G       = 6 L 2^L / G
with G the measured saving from momentum (explore/dmrg/schmidt_momentum.py: G = 0.97 L^2 at L = 4 and 6).
Kagome: a ring of c unit cells has 3c sites and 8^c states but only c momenta."""
import math

def n_mk(L, m, k):
    tot = 0
    for t in range(L):
        g = math.gcd(t, L) if t else L
        per = L//g
        if m % per == 0:
            tot += math.comb(g, m//per)*complex(math.cos(2*math.pi*k*t/L), -math.sin(2*math.pi*k*t/L))
    return int(round((tot/L).real))

print('ring L | states | multiplets | largest (S_z, k) block | largest (S, k) block | flops ring/snake (square, G = 0.97 L^2)')
for L in (4, 6, 8, 10, 12):
    nmk = {(m, k): n_mk(L, m, k) for m in range(L+1) for k in range(L)}
    assert sum(nmk.values()) == 2**L
    mult = sum(math.comb(L, L//2+s)-math.comb(L, L//2+s+1) for s in range(L//2+1))
    nsk = {(s, k): nmk[(L//2+s, k)]-nmk.get((L//2+s+1, k), 0) for s in range(L//2+1) for k in range(L)}
    G = 0.97*L*L
    print(f'{L:6d} | {2**L:6d} | {mult:10d} | {max(nmk.values()):6d} | {max(nsk.values()):6d} | {6*L*2**L/G/(12*L*L):.2f}')
print('kagome ring of c cells (3c sites): flops ring/snake with G = 0.97 c^2')
for c in (2, 3, 4):
    print(f'  c = {c}: {8**c} states, ratio {6*(3*c)*8**c/(0.97*c*c)/(12*(3*c)**2):.1f}')
