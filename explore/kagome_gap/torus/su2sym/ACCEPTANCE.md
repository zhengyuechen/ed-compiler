# Acceptance of edc_su2_sym.py (2026-11-26)

Implementation: `edc_su2_sym.py` and `explore/kagome_gap/torus/su2sym/` were written by another branch (worktree `wt-su2-sym`,
branch `su2-sym`, uncommitted there) and copied here unchanged (sha256 of edc_su2_sym.py begins 0615ffe3bca5f488). The physics study ran
the acceptance below. the cluster tree: `edc/kagome_gap/code/phys/su2sym_tree` (su2repo of main ceb74fc plus these files). Outputs:
`edc/kagome_gap/out/s6su2/su2sym/`.

T = translation by two rows along a2 (rows y -> y + L/2, across the seam x -> x - t), i.e. the chain reversal together with the in-layer
shifts. P = the reflection lat.P. The tool reports them separately (`expect.T`, `expect.P`, `expect.PT`).

## 1. 24 sites, (2,0),(0,4): a test run (H100, 761 MiB sampled peak): PASS

- Eight states, (S2,K) in {0,2} x {0,1} at D = 12 and 200.
- References: the U(1) zipper (su2_to_u1 + certificate-line torus_ident), a full-vector check with an independently built bit permutation,
  and an explicit fixed-Sz Heisenberg action.
- Differences for T, P, PT, H, HT: <= 1.8e-14. CPU and GPU paths agree exactly.
- T^2 = 1, P^2 = 1, PT = TP and [H,T] = 0 all hold on full vectors.
- The K = 1 states separate "reversal only" from the full T (the in-layer shift is a ring translation, eigenvalue -1 at K = 1 for c = 2).
- ED, S = 1, K = 1: both projected class energies lie within 5.3e-6 of the exact level -10.4959913545.

## 2. 48 sites, S = 1, K = 2: a test run (500, 2000) and 4718051 (3000), one H100 each

| D | quantity | native SU(2) | reference | difference |
|---|---|---|---|---|
| 500 | w+ | 0.4996009031205106 | 0.4996009031205106 (CPU 4717127) | 0 |
| 500 | E+ | -20.705242419273553 | -20.705242419273567 | 1.4e-14 |
| 500 | E- | -20.706122351858887 | -20.7061223518589 | 1.3e-14 |
| 500 | HT | 0.01696711274822136 | 0.016967112748221453 | 9.3e-17 |
| 500 | T | -0.0007981937589788185 | -0.000798193758978822 | 3.5e-18 |
| 2000 | w+ | 0.503227538405817 | 0.503228 (CPU 4715910, 6 dec.) / 0.503227538405817 (GPU-U(1) 4717126) | 4.6e-7 (rounding) / 0 |
| 2000 | E+ | -20.814304277220465 | -20.81430428 / -20.81430427722046 | 2.8e-9 (rounding) / 5e-15 |
| 2000 | E- | -20.811525632253236 | -20.81152563 / -20.811525632253232 | 2.3e-9 (rounding) / 4e-15 |
| 2000 | HT | -0.13573828719044984 | -0.13573828719045034 | 5e-16 |
| 2000 | T | 0.00645507681163412 | 0.006455076811634142 | 2.2e-17 |
| 3000 | w+ | 0.504148705292539 | 0.504149 (CPU 4716770) / 0.504148705292539 | 2.9e-7 (rounding) / 0 |
| 3000 | E+ | -20.825615272495313 | -20.82561527 / -20.825615272495337 | 2.5e-9 (rounding) / 2.4e-14 |
| 3000 | E- | -20.822953354415958 | -20.82295335 / -20.822953354415983 | 4.4e-9 (rounding) / 2.5e-14 |
| 3000 | HT | -0.17411859612881794 | -0.1741185961288189 | 1e-15 |
| 3000 | T | 0.008297410585077995 | 0.008297410585078026 | 3.1e-17 |
| 3000 | E | -20.82429535696926 | -20.8242953570 (saved) | 3.1e-11 |

- check48 prints FAIL only for T (all three D) and, at 500, for E+ and HT. Its default tolerance is half the last given digit, and for the
  full-precision references that is 5e-19 to 5e-16. The differences of 1e-18 to 1e-14 are rounding of two different algorithms.
- Every internal check passes: weights sum to 1, w+ E+ + w- E- = E, imaginary parts, consistency between cuts, CG projection residual,
  and H against the saved energy.
- P (reflection, separate field): 0.9993657732 (500), 0.9999097033 (2000), 0.9999325884 (3000).

## 3. Cost at 3000 multiplets

- Wall time of the job: 3 min 23 s for T, P, PT and the H insertions.
  - H terms with identity: 32.9 s.
  - H terms with T: 152.4 s.
  - Environments: 0.9-4.5 s per symmetry.
- Device memory: peak in use 6.16 GB (phase T_H_terms, the H insertion), pool reserved 6.20 GB, nvidia-smi sampled peak 7423 MiB.
- For comparison, the same projection through the U(1) conversion took:
  - CPU: 2 h 19 min.
  - GPU with pair_gpu: 26 min for the projection plus 26 min for the host mirror overlap, 33 GB in use.

## Reproduce

```bash
export TREE=${EDC_ROOT}/kagome_gap/code/phys/su2sym_tree
cd ${EDC_ROOT}/kagome_gap/out/s6su2/su2sym
CMD='check24 device=gpu ed=${EDC_ROOT}/kagome_gap/out/s6su2/ed24.json out=check24.json' bash $TREE/explore/kagome_gap/torus/su2sym/su2sym.sbatch
CMD='check48 refs.json ${EDC_ROOT}/kagome_gap/states/s6su2/t48_S1K2_D500.pkl ${EDC_ROOT}/kagome_gap/states/s6su2/t48_S1K2_D2000.pkl device=gpu out=check48-500-2000.json' TIME_LIMIT=4:00:00 bash $TREE/explore/kagome_gap/torus/su2sym/su2sym.sbatch
CMD='check48 refs.json ${EDC_ROOT}/kagome_gap/states/s6su2/t48_S1K2_c3_D3000.pkl device=gpu out=check48-3000.json' bash $TREE/explore/kagome_gap/torus/su2sym/su2sym.sbatch
```

The refs.json used is `refs48.json` in this directory.
