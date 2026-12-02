# Start vectors for su2ed Lanczos: valence-bond and variational starts (2026-12-02)

Question: how many full matrix-vector products (Hv) does a good start vector save in the Lanczos ground-state
calculation of the kagome Heisenberg model?  Two kinds of start were measured on small tori, in the sector layout of a
large odd-site run: momentum Gamma, total spin S = 0 (even N) or 1/2 (odd N), one parity of the 180-degree rotation
(the parity with the lower ground state).

* Nearest-neighbour valence-bond (NNVB) starts: every nearest-neighbour dimer covering (one free spin for odd N),
  converted into su2ed coordinates; the lowest Rayleigh-Ritz vector of their span ("VB"), and of the span of
  {V, HV, H^2 V} ("expanded").
* Variational starts of controlled accuracy: Ritz vectors of a random-start run taken when its energy error first falls
  below 1e-2 ... 1e-8 (their errors sit in the low-lying states, as for DMRG or other variational states).

Every run is plain two-vector Lanczos without reorthogonalisation; counts are steps (= products) until the lowest Ritz
value is within the stated error of the exact sector ground state, or until the residual estimate beta_n |s_n| is below
the stated value.

## 1. Valence-bond starts

Steps to energy error 1e-10 / residual 1e-8; "weight" = weight of the start in the (possibly degenerate) ground space.

| N | S | coverings | VB weight | VB start | expanded (weight) | random start |
|---|---|---|---|---|---|---|
| 15 | 1/2 | 480 | 0.988 | 19 / 27 | 16 / 23 | 46 / 55 |
| 18 | 0 | 128 | 0.945 | 20 / 29 | 16 / 28 | 38 / 52 |
| 21 | 1/2 | 2,688 | 0.950 | 38 / 56 | 33 / 52 (0.9995) | 63 / 82 |
| 24 | 0 | 512 | 0.899 | 34 / 52 | 31 / 50 | 74 / 100 |
| 27 | 1/2 | 13,824 | 0.795 | 59 / 91 | 50 / 83 (0.997) | 93 / 128 |
| 30 | 0 | 2,048 | 0.804 | 116 / 159 | 99 / 148 (0.979) | 146 / 181 |

Ratio random / VB start (energy, residual): 2.4/2.0, 1.9/1.8, 1.7/1.5, 2.2/1.9, 1.6/1.4, 1.26/1.14.  The saving
shrinks with N: the VB weight falls and the sector gap closes (30 sites: lowest levels -13.1514, -13.1274, -13.1085),
so the gap-limited part of the count dominates.  The expanded start costs 2 x (number of VB vectors) extra products
(27 sites: 3,072; 30 sites: 416) and saves 9 and 17 steps.  The 21- and 27-site sectors have a doubly degenerate
ground state.

Checks: covering counts equal 2^(N/3+1) on the even tori; the converted coverings reproduce brute-force S_z norms and
energies of their momentum projections (12, 15, 18, 21 sites); the two parities together reproduce each covering's
norm and energy to 1e-14.

## 2. Variational starts of controlled accuracy

Steps to energy error 1e-10 / residual 1e-8 from a start with the given energy error (27 sites, S = 1/2; random
start 93 / 128):

| start energy error | 1e-2 | 1e-3 | 1e-4 | 7e-6 | 9e-7 | 9e-8 | 8e-9 |
|---|---|---|---|---|---|---|---|
| steps | 63 / 96 | 58 / 93 | 52 / 87 | 44 / 83 | 28 / 79 | 21 / 75 | 15 / 64 |

21 and 24 sites give the same shape.  A start saves about 1.5x at energy error 1e-2 to 1e-3, 2x at 1e-5 and 3-4x only
at 1e-6 to 1e-7 when the target is the energy; for a residual target even a start with energy error 1e-8 saves about
2x (a restart loses the Krylov space; the residual still has to fall from about 1e-4).

## 3. Reading

A start vector removes the part of the Lanczos count that brings its overlap up; the rest is set by the gap of the
sector and the accuracy asked for.  For a large odd-site torus the measured trend gives well under 2x from NNVB or
moderately accurate variational starts, before the cost of building the start in the solver's basis is counted (in
su2ed the three parts are the three sublattices, so every nearest-neighbour bond, and every dimer, joins two parts).

## Reproduce

    python explore/su2ed/vbstart.py 2 1 -1 3 600 check     # 21 sites (check: brute-force S_z comparison)
    python explore/su2ed/vbstart.py 3 0 0 3 800            # 27 sites
    python explore/su2ed/vbstart.py 3 1 -1 3 800           # 30 sites
    python explore/su2ed/proxy_start.py 3 0 0 3 800        # variational starts of controlled accuracy, 27 sites
