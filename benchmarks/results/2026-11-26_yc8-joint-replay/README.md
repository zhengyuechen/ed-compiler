Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# YC8 two-layer excitation solve: two levels from one replay (2026-11-26)

ed-compiler branch `joint-replay`: `dcb44bb`, `05b8ea5`, `bd36830` (based on main `3a814a6`). Not merged into main, not pushed to any remote.

## What changed

The original procedure of `ExcitationGPU.lowest(residuals='true')`:
1. one pass of two-vector Lanczos, m products;
2. the second level replays the whole Lanczos once, with the sum kept on the card, plus 1 product for the true residual;
3. the lowest level is replayed once more by `ground_state_vector`, again with the sum on the card, plus 1 product, with refinement if needed.

The two Ritz vectors are linear combinations of the same set of Lanczos basis vectors. The new procedure `replay='joint'` (the default on the branch) replays only once:
- each basis vector is generated only once, copied to the host in chunks, and accumulated into both sums at the same time;
- both sums live in host memory, 6.16 GB each;
- the copy and the host accumulation run in a background thread on a separate CUDA stream, in parallel with the product of the same step; the main thread waits for it only just before it overwrites v.

After that each level uses 1 product for its true residual, and the lowest level keeps the original refinement. The original path is kept as `replay='separate'`.

Files changed:
- `edc_hubbard_sym.py`: `_coef` of `lanczos` can be two-dimensional, and one replay returns several vectors; `ground_state_vector(psi=)` accepts an already replayed vector.
- `edc_uexc_gpu.py`: `replay=` and `replay_host=` options for `_residuals` and `lowest`, actual product counts, per-stage timing.
- `explore/kagome_inf/region_test.py`: `replay=`, `replay_host=` options.
- `explore/kagome_inf/check_joint_replay.py`: GPU check script.
- `test_replay.py`: CPU bit-for-bit check.

The coefficients of the lowest level are taken from the result with `select_range=(0, 0)`, exactly the same as used by `ground_state_vector`. Check a test run found that taking column 0 of the full decomposition differs by about 4e-13, and in one case also by a sign, hence the current form (`bd36830`).

## Checks

**4718870** (CPU part): `test_replay.py` passes. On the 27-site kagome, the two vectors from one replay with a two-dimensional `_coef` are bit-for-bit identical to the results of two one-dimensional replays. The GPU part stopped because the check script lacked `ex.residuals = []`; the script has been fixed (`05b8ea5`).

**4718985** (GPU part, YC8 D=120, <node>): 178 PASS, 0 FAIL. Four cases:
- A: single layer, p=0;
- B: merged layers, slab blocked by 12 label-segment groups;
- C: single layer, p=π/2 (complex);
- D: single layer, 3 levels.

Results:
- With the sum on the card, the vectors and true residuals of all levels are bit-for-bit identical to the original path.
- With the sum on the host, the vectors differ by 2e-16 relative and the residuals by about 1e-11 relative (different floating-point rounding on the host). Background overlap and synchronous accumulation are bit-for-bit identical to each other.
- Product counts: A 272→137, B 348→175, D 408→138 (down to about one third with 3 levels).
- The on-card usage peak (in-use) is lower than the original path in every case.
- Forced refinement and an exception thrown in the background thread both pass: the error reaches the caller within 6 ms, with no leftover thread.

## Production scale: 4718986 vs 4718052

Inputs and settings:
- The same state: `states_yc8p9_4718052/yc8_D1560.pkl`.
- The same parameters: `cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=4`, with `replay=joint replay_host=1` added for the new job.
- The engine is the `twist_pi/code_fine` used by 4718052, with only the 5 files from the branch swapped in (each checked against `inputs.sha256`).
- Nodes: 4718986 on <node>, 4718052 on <node>. In the solve stage both take 8.13 s per product (2529.5/311 vs 7605.9/935), so the node speeds are the same.

**Merged layers (two layers):**

| | 4718052 (per-layer replay) | 4718986 (one replay) |
|---|---|---|
| Two levels | 0.16459277659197766, 0.1690436334775693 | identical |
| True residuals | 4.8676522000666e-08, 2.2544147488813e-06 | 4.8676521998842e-08, 2.2544147488893e-06 |
| \|⟨x0\|x1⟩\| | 9.014766168789767e-11 | 9.014765973633376e-11 |
| Products: solve + residual stage | 311 + 624 (formula count; actual 622) | 311 + 312 (actual count: replay 310, check 2) |
| Solve wall clock | **7,605.9 s** | **5,559.6 s (−26.9%)** |
| of which solve stage | about 2,530 s (inferred from 8.13 s per product) | 2,529.5 s |
| of which residual stage | about 5,076 s | 3,030.2 s (replay 2,996.0 s, check 33.8 s) |
| On-card usage peak (memhook) | 72.6 GB | 66.8 GB |
| nvidia-smi peak (region-test part) | 75,955 MiB | 70,095 MiB |
| Host memory peak | 34.4 GB (including the VUMPS row) | 47.3 GB (sacct) / 49.5 GB (time -v), limit 64 GB |

**Single layer:**

| | 4718052 | 4718986 |
|---|---|---|
| Two levels, true residuals | 0.1675218140978224, 0.17345502612543667; 7.9e-08, 1.5e-06 | same |
| Products | 746 | 497 |
| Solve wall clock | 337.0 s | 226.5 s (−32.8%) |
| Main thread waiting for background sum | — | 0.5 s |

GPU memory of 4718986:
- After 4718052 entered the replay stage, the nvidia-smi reading rose from 70,077 MiB to 75,955 MiB; the extra is exactly the sum vector kept on the card.
- 4718986 stayed at 70,079–70,095 MiB throughout the region test, level with the solve stage.

## What was not achieved: the overlap is not fully hidden at two-layer scale

In the two-layer replay stage each product took 9.66 s, versus 8.13 s in the solve stage. The extra is exactly the time the main thread waits for the background thread: 471.5 s in total, 1.52 s per step.

The background thread's own work is small:
- copy (timed with CUDA events) 0.12 s per step;
- host accumulation 2.22 s per step.

Together these are far below the 8.1 s product. So the problem is not the amount of work but that the copy or the accumulation did not truly run in parallel with the product. There are two possible causes, not yet distinguished:
- the side stream's device-to-host copy was queued behind the main stream's product;
- the background thread cannot get the GIL.

The overlap is normal both at D=120 and for the single layer at D=1560 (waits of 0.016 s and 0.5 s respectively).

With full overlap, the residual stage would be about 2,525 s and the two-layer total about 5,090 s (−33%). The next step is to run only about 20 Lanczos steps on the D=1560 state with per-step timestamps added to locate the cause (about 10 min of H100), **not yet done**.

In addition, host memory holds two extra 6.16 GB sums. The host peak of 4718986 is 49.5 GB, limit 64 GB. At larger bond dimension, `--mem` must be raised accordingly.

## Reproduction

```bash
# the cluster: edc/joint_replay_20261126/tree = code_fine + the 5 files from the branch (inputs.sha256)
cd ${EDC_ROOT}/joint_replay_20261126 && sbatch check2.sbatch                                  # 4718985 = check
cd ${EDC_ROOT}/joint_replay_20261126 && sbatch --dependency=afterok:<check job id> jr1560.sbatch   # 4718986
```

Raw data:
- `run_4718986/`: JSON, logs, timestamped smi, sbatch, reference JSON;
- `check_4718985/`: check JSON and logs;
- `check_4718870_4718920/`: logs of the first two checks.
