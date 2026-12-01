# Several GPUs for the layer DMRG: real-space parallel prototype (branch mgpu-dmrg, 2026-11-30)

Question: can the U(1) finite-cylinder GPU DMRG (`edc_dmrg_*`, production class `DMRGGPU3g1slab` = dmrg-shared-slab)
use several H100 cards efficiently?  Measured: time to a fixed energy error on one card and on two cards.  Four cards
were not timed (the cluster limit for these runs was two cards); four ranks were run on two cards for convergence only.

## Candidates and choice

| scheme | per card | communication | estimate for us (`cost_model.py`, one-card record of YC8 16 rings D=3200) |
|---|---|---|---|
| (a) real space: Stoudenmire, White, PRB 87, 155137 (2013), arXiv:1301.3494 | one block of layers, the unchanged engine | at the cut bonds only, once per half sweep: one layer tensor and two environments | closing sweep 46.8 s -> 26.4 s on 2 cards (1.77x), 19.0 s on 4 (2.46x), before any change in the number of sweeps |
| (b) term split | 1/p of the coupling terms (slabs and stacked products) | all-reduce of the n numbers of every product (n = 1.05e8 for the largest layer: 6.8 ms at 124 GB/s per product on 2 cards) | product 1.47x, closing sweep 1.30x on 2 cards; 1.54x on 4 (upper bounds: LH M, U RH, layer Hamiltonian, layouts, Lanczos and moves stay whole) |
| (c) operator parallelism of ab initio DMRG: Xiang, Jia, Fang, Li, JCTC 2024 (arXiv:2311.02854); Menczer, Legeza et al., JCTC 2024 (arXiv:2407.07411) | = (b) with O(K^2) operators per product | broadcast of the trial vector, reduction of the sigma vector, per product (NCCL) | same as (b): built for hundreds of operator terms per product; a Heisenberg bond has a few tens |

Chosen: (a).  The per-product work of (b) is only ~10x the vector it has to reduce, and three quarters of a sweep
(solve and moves outside the stacked products) would not be split.

What was read: SW 2013 in full (algorithm, Fig. 1-4, Sec. III: 4 nodes, 6 days instead of 18-21; Appendix: accurate
SVD for Lambda^-1; "parallel DMRG gives slightly worse results compared to serial DMRG for the same number of sweeps").
Xiang et al. (arXiv v2, Dec 2023): parallel scheme, Tables 3-4 (Tsweep speed-up 1.7-1.8x per doubling of nodes at
the start of the scaling; communication < 10 % of the Hx time for D >= 5000 on 32 nodes).  Menczer et al. 2024:
abstract only (hybrid CPU-multi-GPU, 246 TFLOPS on one DGX-H100).  The arXiv number 1301.1513 in the request is a
different paper; SW is 1301.3494.

## The prototype (`edc_dmrg_rsp.py`)

Single-layer DMRG with expansion, as the engine; SW's Psi_L V Psi_R form at each cut bond with V = Lambda^-1; staggered
pattern of SW Fig. 4.  The boundary step runs on the right rank: merge (move_right of the left rank's last layer, with
the sweep's expansion, into V C_b), single-layer solve of layer b with exact environments, two-centre split with all
Schmidt values kept.  Option `cutsweep=1`: after the first solve of b also move_left(b) with expansion, solve b-1,
move_right(b-1) with expansion, solve b (the cut bond is enriched from both sides).  `lrsolve=0`: the left rank sends its
last layer unsolved (the cut solves it).  Start: one serial D/4 sweep (bit-identical on every rank, digest checked),
whose leftward half splits at the cuts.  Every solve is the energy of a consistent MPS; the report uses the solves at
the cuts only.  Links: edc_link CUDA IPC (NV6 between the two cards of a node).

Correctness: the serial setup is bit-identical to the first sweep of the one-card run (all 28 solve energies equal);
the two-card run at D=1200 repeated in two jobs gave identical energies in all 11 shared sweeps.  Energies are
variational; agreement with one card is below.

## Results (H100 80GB, the cluster general-short, two cards per job, 4 host cores per rank, engine dmrg-shared-slab)

Kagome YC8, S_z = 0, K = 0, schedule of edc_dmrg_gpu.run with 11 sweeps at D (13 in all).  Error = E - E_ref, E_ref =
lowest one-card energy of the case.  Times from the start of the engine build; a parallel run counts only the solves at
its cut bond.  One-card runs were made two at a time (seed 0 and 1 on the two cards: same host load as a two-rank run).

**A: 10 rings, N = 116, D = 3000** (E_ref = -51.2124191719, one card with a small expansion kept in the last sweeps;
one card with the standard schedule ends 1.7e-6 above it).  Cut bond 9.

| run | cards | total s | final error | t(1e-3) | t(3e-4) | t(1e-4) | t(3e-5) | t(1e-5) |
|---|---|---|---|---|---|---|---|---|
| one card, seed 0 | 1 | 377.9 | 1.7e-6 | 169.2 | 197.7 | 216.8 | 267.1 | 330.6 |
| one card, seed 1 | 1 | 382.3 | 1.1e-5 | 168.6 | 196.5 | 216.8 | 286.4 | – |
| plain merge | 2 | 206.0 | 2.19e-4 | 112.7 (1.50x) | 153.5 (1.29x) | – | – | – |
| cutsweep + lrsolve=0 | 2 | 235.0 | 9.95e-5 | 116.8 (1.45x) | 131.3 (1.51x) | 234.9 (0.92x) | – | – |
| cutsweep | 2 | 283.0 | 2.50e-4 | 178.1 (0.95x) | 240.4 (0.82x) | – | – | – |
| same two, small expansion in the last sweeps | 2 | 238.3 / 209.4 | 9.7e-5 / 2.1e-4 | 1.48x / 1.51x | 1.53x / 1.29x | 0.91x / – | – | – |

**B: 16 rings, N = 188, D = 3200** (E_ref = -82.7734424187).  Cut bond 15.  The one-card run with seed 1 stayed in
another state 7.6e-2 higher (995 s), so a second reference is missing.

| run | cards | total s | final error | t(1e-3) | t(3e-4) | t(1e-4) | t(3e-5) | t(1e-5) |
|---|---|---|---|---|---|---|---|---|
| one card, seed 0 | 1 | 777.6 | 0 | 357.8 | 408.0 | 478.5 | 605.7 | 704.8 |
| cutsweep | 2 | 443.4 | 2.05e-4 | 247.6 (1.44x) | 336.8 (1.21x) | – | – | – |

Per sweep the two-card run is fast: the last four closing sweeps take 31.1/24.0/15.7/12.7 s against 62.5/38.6/27.0/
22.1 s (A, plain merge) and 71.8/48.4/32.6/25.6 s against 132.3/93.4/60.2/46.8 s (B): 1.6-2.0x.  Whole runs (same
13 sweeps): A 1.83x (plain), 1.61x (cutsweep + lrsolve=0); B 1.75x.

Communication: 0.11-0.13 s of data transfer per rank per run (0.03-0.06 % of the wall time) for 4.4-7.0 GB sent per
rank over CUDA IPC (NV6, ~120 GB/s).  Waiting at the cuts: 14-32 % of the left rank's time (load imbalance of the two
blocks plus the boundary step, which runs on the right rank while the left one waits; the boundary step itself is
7.7 s per run with the plain merge, 31-44 s with cutsweep).  Device memory per card: pool peak 44-56 GiB against
50-62 GiB on one card: the Krylov space of the largest layer, which every rank holds, dominates.

Small checks (two cards; four ranks run two per card): YC8 5 rings D=400, p=2: plain merge 2.5e-4 above one card,
cutsweep reaches the one-card energy (2.7e-6 below it) and all thresholds 1.6x faster.  YC8 10 rings D=300, p=4: plain
2.4e-3, cutsweep 6.5e-4 above one card after the same 11 sweeps (one card still converging).  At D=1200 (10 rings) all
runs, one and two cards, sit on a plateau near -51.110 before leaving it in the closing sweeps: not usable for timing.

## Verdict

Real-space parallel sweeps scale (1.6-2.0x per sweep on two cards, negligible communication), but the converged
energy does not: the two-card runs at D = 3000-3200 stop 1e-4 to 2.5e-4 J above the one-card energy (2e-6 to 5e-6
relative) after the same sweeps, and no variant tried (two-sided enrichment at the cut, no left solve, small
expansion in the last sweeps; more serial warm-up was tried only at D <= 1200, where it narrowed the gap) removes it.  Time to a fixed error: 1.3-1.5x for errors
1e-3 to 3e-4, no gain (0.92x) or not reached at 1e-4, not reached at 3e-5 and below.  The cut environments are stale
for a whole sweep while the single-layer update cannot repair a bond space once the expansion is switched off; SW used
two-site updates.  Per-card memory is not reduced.  Not worth integrating in this form; untested next steps: a
two-layer update at the cut, moving the cut between sweeps, finishing with one-card sweeps; for memory, distributed
Krylov vectors.

## Reproduce

Code on the cluster: ${EDC_ROOT}/code_mgpu_dmrg (COMMIT file); each job copies it to
${EDC_ROOT}/mgpu_dmrg_runs/<job>/tree and writes its JSON and logs there.

    sbatch serial2.sbatch 10 4 3000 58 0 sweeps=11                      # one card, seeds 0 and 1
    sbatch serial2.sbatch 16 4 3200 94 0 sweeps=11                      #
    sbatch test_small.sbatch; sbatch variants.sbatch                     # logic and variants
    sbatch --export=ALL,TAG=rsp2_L10_D3000 test_and_p2.sbatch 10 4 3000 58 0 bounds=9 sweeps=11   #
    sbatch timing_p2.sbatch; sbatch tail.sbatch                          #
    python rsp_assess.py one_card.json ... -- prefix ...                 # tables above
    python cost_model.py one_card.json bounds=15                         # estimate of (a) and (b)
