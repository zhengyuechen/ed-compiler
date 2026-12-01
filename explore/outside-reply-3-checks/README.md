# Checks of the outside model's third reply (kagome ED / DMRG ideas), 2026-11-22

Written by another study at request; independent of the ed-compiler code. Pure counting and small sparse
diagonalisations (seconds on the Mac).

- `check_reply_counts.py`: builds the kagome 4x4 (48 sites, 192 operations) and (2,2),(-2,4) (36 sites, 144 operations)
  tori from geometry and counts by Burnside's lemma. Confirms: 48 sites, Gamma A1: S_z = 0 spin-flip even 83,979,009,353,
  S = 0 6,718,373,736 (ratio 12.499901); the subgroup chain T > {x+y even} > 2T > {0,(2,2)} gives blocks that all 192
  operations map onto blocks (24, 12, 6 blocks at sizes 2, 4, 8); 36 sites: 8,192 nearest-neighbour dimer coverings,
  3,319,551 Gamma A1 singlets; the binomials and the K = 0 quartet count 540,672 of 477,638,700 singlets.
- `check_reply_magnons.py`, `check_reply_magnons4.py`: states at n * eps1 (eps1 = -3 J) at saturation, nearest-neighbour
  Heisenberg. (2,2),(-2,4) cluster: 13, 55, 71 for n = 1, 2, 3 and 8 for n = 4 (the reply's 71 and 8). 3x4 cells: 71 and 5.
  The n = 4 count needs the block method of the second script; single-vector Lanczos (first script) misses copies.

Not checked: the 6j count (109 outputs per bond), the 12-site end-to-end run, the Schmidt-label counts, the dimer
block-Lanczos energies, the truncation errors on 18 sites.

## Fourth reply (layout of the state vector, kernel and multi-GPU ideas), same day

- `check_reply4_42b.py`: kagome 42b, period vectors (-2,4),(4,-1), 14 translations x inversion x spin flip, from geometry.
  Confirms: compact Gamma / inversion-even / flip-even S_z = 0 sector 9,611,923,777 (76.895390 GB FP64); expanded
  spectator layout 11,802,838,470 for each of the three sublattices (22.7937 % more), 85 spectator representatives with
  seven up spins; faithful translation character with even spin flip 19,223,420,617 (two complex vectors 615.149460 GB).
- Read in the code (commit 9fc787d): the on-the-fly exchange loop of `edc_sub.py` does `index_of(r)`, `BITS[f >> 6]`,
  `RANK[f >> 6]` + popcount, then the vector load, as the reply says; `ground_energy()` passes only
  `(tol, maxit, seed, nev, stable)` to `ground_energy_multi`, so `v0`, `keep`, `rtol`, `etol` are dropped on several GPUs
  (`scan(warm=True)` therefore starts cold there).

Not checked: the 24-site three-layout matvec and its reproducer, the 30-site CPU timing (1.26x), the 7,691,243,700 rows in
trivial-stabiliser blocks, the 277,131 self-paired labels, the sampled multi-GPU communication figures, the 18-site LOBPCG
iteration counts.
