Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# gpu3p / gpu3e / gpu3ge independent acceptance test (one H100, 2026-11-26)

The object of the acceptance test is the external session's patch `ed-compiler-gpu3e.patch` (adds `edc_dmrg_gpu3e.py`; in moves, the host factorisation is changed to a thread pool + two-pass batched transfer + an eigendecomposition of $CC^T$ for the small square-matrix factor). The comparison objects are production v3g (`edc_dmrg_gpu3g.DMRGGPU3g`) and the 1slab used in kagome production (`edc_dmrg_gpu3g1slab.DMRGGPU3g1slab`). The production default is unchanged, and the patch has not been merged into the ed-compiler repository.

## Conclusions

1. **Correctness passes.** 18-spin comparison with ED: clean v3g and patched v3g/gpu3p/gpu3e/gpu3ge at D=512 all have singlet and triplet errors of $+2.4$–$2.5\times10^{-11}$ and $+2.8\times10^{-11}$. The patch's own `test_dmrg_gpu3e.py` passes completely on the card. On real D=2400 blocks, gpu3p agrees with v3 bit for bit; gpu3e's kept number $k$ is identical to the reference on 857 heavy blocks, the maximum angle of the kept subspace is $3.9\times10^{-6}$ (the $\alpha=10^{-6}$ sweep), and the truncation error exceeds the optimal value by $\le 5.6\times10^{-15}s_0$.
2. **YC6 60 spins D=2400: the predicted 41 s → 31–32 s is realised.** Warm runs, 3 seeds: S_z=0 full run 40.8 → 31.7 s (−8.4 to −10.1 s per pair, v3g's own seed range 3.6 s); S_z=1 45.1 → 36.1 s. Process wall clock to $3\times10^{-5}$ is 4.0–5.3 s faster per pair, more than the seed range (2.2–3.3 s). To $10^{-4}$ it is 2.3–6.2 s faster per pair, not more than this metric's 6.6 s range.
3. **The gain comes mainly from the thread pool.** Full-run breakdown (seed 0, S_z=0): v3g 40.9 s; batched transfer and eigh only, no thread pool 38.1 s; thread pool on, SVD kept (gpu3gp) 32.8 s; everything on (gpu3ge) 32.5 s.
4. **YC8 56 spins D=2400 (production 1slab): 6.9–9.1 s faster per pair (about 8%).** moves 16–17 s → 9–10 s, products unchanged. For S_z=0 the full runs of the two seeds differ by 8.6 s, more than one pair's lead (6.9 s); by the literal criterion of the YC8 S_z=0 full-run lead does not exceed the seed fluctuation, but all 4 pairs are negative, and the drop in the moves part is independent of the seed.
5. **Energy, true residual and GPU memory are unaffected.** Final-state energy differences are $\le 3.7\times10^{-7}$ for YC6 and $\le 2.3\times10^{-6}$ for YC8, with mixed signs and no bias. Final central-layer true residuals are all 3–10% of the tolerance. The in-use peak measured by the cupy memory hook is 11.4 / 11.5 GiB; the pool peak and the nvidia-smi peak differ between the two versions by no more than the run-to-run fluctuation.
6. **Side finding: the problem with the device factorisation path (v3d/gpu3gd).** The "first gpu3d run takes an extra 12–44 s, cause unknown" in is reproduced here as about 51 s extra. The cause is that the CUB reduction kernels used by the `.all()` / `.max()` checks in `_factor_device` are JIT-compiled on first use: 8 new cubins of about 180 KB, such as `cupy_cub_all_pass*`, appear in the cache directory, 5–16 s each; in the second process, which reads the cache, factor_dev drops from 57 s to 5.4 s with no recompilation. In addition, v3d does no tail correction, and on the real blocks of the $\alpha=10^{-6}$ sweep 8 blocks have a $k$ different from the reference, with a kept-subspace angle up to 0.61. gpu3e's tail SVD correction fills exactly this gap.

## Environment and versions

| Item | Value |
|---|---|
| Code | clean = ed-compiler HEAD `5af17cc` (`git archive`: `*.py`, `bench/`, `pyproject.toml`, `README.md`); patched = clean + patch (`patch -p1`). The engine files on both sides have identical md5 (`edc_dmrg.py` 975319717f0a, `edc_dmrg_gpu.py` f59807d8b2da, `edc_dmrg_gpu3.py` 9f6b0a4cf887, `edc_dmrg_gpu3g.py` 1bf6d26df076, `edc_dmrg_gpu3g1slab.py` 07a730be6753), identical to the the cluster frozen copy `dmrg_gpu/v3g_1slab` |
| Patch | sha256 `0a58ebfe20b5925c…`; `edc_dmrg_gpu3e.py` md5 `f87d41a4bb354ba0…` (`inputs/SHA256SUMS`, `inputs/PROVENANCE.txt`) |
| Hardware | one H100 80GB HBM3 (driver 580.105.08), 4-core Xeon Gold 6448Y; YC6 on <node>, YC8 on <node>, probe on <node> |
| Software | the cluster `edc/venv`: numpy 2.5.5, scipy 1.18.1, cupy 14.2.0, OpenBLAS 0.3.34; `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=4`, `EDC_DMRG_THREADS=4`; thread pool defaults to 4 threads |
| Schedule | `edc_dmrg_gpu.run`, i.e. the bench60 schedule: 2 warm-up sweeps + 9 full-D sweeps ($\alpha$ = 1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 1e-5, 1e-6, 0, 0), K=0 |
| Cold/warm | cold = new process + empty cupy kernel cache and EDC compile cache; warm = new process + cache already filled by the same version. Each process runs only one state |
| Jobs | smoke tests 4716513, 4716518, 4716521 (general-short, CPU, fakecupy); YC6 4716522; YC8 4716547; routing probe 4716607 |

"pre" is the time from process start to the start of the schedule (imports, CUDA context, engine build); "to x" is pre plus the elapsed time at the end of the first sweep that goes below the target. The S_z=0 (60 spins) target is relative to bench60's block2 reference −26.64456; S_z=1 relative to's −26.50886226; YC8 relative to the lowest value of this set of runs.

## YC6 60 spins, D=2400 (a test run, alternating on the same card, order rotated within each pair)

| Seed | S_z | Full run s v3g → ge (diff) | Process wall clock | To 1e-4 | To 3e-5 | moves | ΔE (ge−g) | True residual/tolerance | Pool peak GiB | smi peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 40.9 → 32.5 (−8.4) | 43.7 → 35.3 | 23.5 → 17.3 | 26.6 → 22.6 | 19.7 → 11.1 | −3.4e-09 | 0.05 / 0.05 | 73.3 / 77.3 | 73.9 / 77.9 |
| 1 | 0 | 39.0 → 30.0 (−9.0) | 41.6 → 32.7 | 17.8 → 15.5 | 24.6 → 19.9 | 20.0 → 10.8 | −4.9e-08 | 0.06 / 0.06 | 77.3 / 77.2 | 78.0 / 77.8 |
| 2 | 0 | 42.6 → 32.5 (−10.1) | 45.2 → 35.2 | 24.5 → 20.9 | 27.9 → 22.9 | 20.2 → 10.5 | −9.9e-09 | 0.05 / 0.04 | 77.8 / 77.9 | 78.4 / 78.5 |
| 0 | 1 | 46.0 → 36.2 (−9.8) | 49.1 → 39.1 | 30.8 → 25.5 | 30.8 → 25.5 | 20.3 → 10.5 | −1.4e-07 | 0.06 / 0.06 | 73.0 / 72.7 | 73.7 / 73.3 |
| 1 | 1 | 43.8 → 35.1 (−8.6) | 46.9 → 37.8 | 24.5 → 20.8 | 28.7 → 23.7 | 19.8 → 11.1 | −2.8e-07 | 0.03 / 0.04 | 72.6 / 72.7 | 73.2 / 73.3 |
| 2 | 1 | 45.5 → 36.8 (−8.7) | 48.4 → 39.5 | 30.7 → 25.9 | 30.7 → 25.9 | 20.2 → 11.4 | +3.7e-07 | 0.07 / 0.08 | 74.7 / 68.2 | 75.3 / 68.8 |

- Cold start (seed 0, S_z=0): v3g full run 45.7 s, process wall clock 49.1 s; gpu3ge 37.7 s, 41.1 s. Cold is about 5 s slower than warm (kernel compilation in the first sweep, plus 0.6 s more in pre), the same for both versions, so the gain is the same under a cold start.
- In-use peak (cupy memory hook, untimed): v3g 11.4 GiB, gpu3ge 11.5 GiB.
- moves breakdown (range over the three S_z=0 seeds, seconds): v3g Gram/Cholesky 5.3–5.5, small square-matrix SVD 7.8–8.1, small-block host SVD 2.8–3.7, assemble 1.6; gpu3ge respectively 2.3, 2.5–2.7, 1.3–1.4, 2.6–2.8. gpu3ge's assemble takes about 1.1 s more: $P=L_2^{-T}U_{c,k}$ and $U_{c,k}^TC$ are now computed on the host after truncation, which sits on the critical path.

**Full-run breakdown (seed 0, S_z=0, warm):**

| Version | Content | Full run s | moves | factor_all | To 3e-5 |
|---|---|---|---|---|---|
| gpu3g | production | 40.9 | 19.7 | 16.3 | 26.6 |
| gpu3ge, `EDC_FACTOR_THREADS=1` | batched transfer + eigh, no thread pool | 38.1 | 16.8 | 12.0 | 25.4 |
| gpu3gp | thread pool + batched transfer, SVD kept | 32.8 | 11.6 | 7.2 | 22.3 |
| gpu3ge | everything | 32.5 | 11.1 | 6.3 | 22.6 |
| gpu3gd run 1 / run 2 | all heavy blocks on the device (v3d algorithm) | 84.7 / 33.0 | 63.5 / 11.8 | 60.3 / 8.6 | 74.8 / 23.5 |
| gpu3 → gpu3p → gpu3e | the same changes applied to v3 (no grouped GEMM) | 56.0 → 47.9 → 46.7 | 19.6 → 11.0 → 10.2 | | 40.3 → 36.3 → 35.2 |

## Real block sizes and time per path

**Block-size distribution** (v3g, seed 0, S_z=0, 216 moves over the 9 full-D sweeps; full table in `yc6_4716522/summary.md`): each move has about 45 blocks, of which about 12 satisfy the heavy-block rule ($n\ge48$, $m\ge4n$). The largest heavy-block column count falls in 192–384; the 768 in the patch's estimate does not occur. Weighted by $mn^2$, blocks with $n\in[192,384)$ and $m/n\ge16$ account for 51%, and those with $n\in[96,192)$ and $m/n\ge16$ for 22%. The number of heavy blocks falling back to host SVD varies with seed and S_z (v3g 6–36 times, gpu3ge 14–42 times, concentrated in sweeps 6–9 at $\alpha=10^{-3}$–$10^{-6}$), with no systematic difference between the two versions; YC8 has 0.

**The same set of real blocks (dumped from v3g sweeps 4, 9 and 11, 72 moves in total, 3.7 GB, kept on the cluster at `gpu3e_accept/dump/4716522`), sum of whole-move time per path (seconds, best of 2):**

| Sweep | v3 | 3p 1 thread (batched transfer) | 3p 4 threads (+thread pool) | 3e 1 thread (+eigh) | 3e 4 threads (everything) | v3d (device) |
|---|---|---|---|---|---|---|
| 4 (α=1e-2) | 1.338 | 1.132 | 0.578 | 0.982 | 0.533 | 0.979 |
| 9 (α=1e-6) | 2.274 | 2.117 | 1.054 | 1.722 | 0.912 | 0.781 |
| 11 (closing sweep) | 1.851 | 1.721 | 0.872 | 1.408 | 0.736 | 0.904 |

**Per block, per path (sweep 9, host single-threaded, median in ms):**

| n | m/n | Blocks | Current route | Host full SVD | v3 heavy-block path | 3e host path | Device Cholesky QR2 + eigh | Device Householder QR + host SVD | Device SVD |
|---|---|---|---|---|---|---|---|---|---|
| 16–48 | ≥16 | 41 | host SVD | 1.17 | 0.58 | 0.48 | 1.00 | 0.33 | 1.51 |
| 48–96 | ≥16 | 43 | heavy block | 15.5 | 1.04 | 0.98 | 1.40 | 1.07 | 4.30 |
| 96–192 | 4–16 | 59 | heavy block | 10.9 | 4.85 | 3.99 | 2.20 | 3.71 | 10.8 |
| 96–192 | ≥16 | 35 | heavy block | 50.7 | 2.67 | 2.24 | 2.25 | 2.72 | 8.76 |
| 192–384 | 4–16 | 72 | heavy block | 29.6 | 13.5 | 10.9 | 3.14 | 10.2 | 20.5 |
| 192–384 | ≥16 | 48 | heavy block | 197 | 11.9 | 8.71 | 3.15 | 11.0 | 21.9 |

How to read: for blocks with $n<96$, host Cholesky QR2 is faster than device Cholesky QR2, which suits the thread pool; for blocks with $n\ge192$, device Cholesky QR2 + eigh is about 3× faster than single-threaded host, roughly level with the 4-thread pool; for blocks with $n\ge96$, device Householder QR (cuSOLVER) is 1.2–3.5× slower than device Cholesky QR2, and for $n<96$ it is slightly faster, but the total volume of these blocks is small; device SVD is the slowest across the board.

**Accuracy (heavy blocks, reference = device Householder QR + host SVD, each path with its own truncation):**

| Sweep | Path | Heavy blocks | $k$ differs | Max angle | Singular-value error/$s_0$ | Relative error near truncation | Truncation excess over optimal/$s_0$ | Blocks with a $<10^{-5}s_0$ tail |
|---|---|---|---|---|---|---|---|---|
| 4 | v3 = 3p | 365 | 0 | 6.9e-13 | 2.4e-15 | 5.3e-14 | 3.0e-15 | 73 |
| 4 | 3e | 365 | 0 | 2.7e-08 | 4.5e-13 | 4.7e-09 | 3.7e-15 | 73 |
| 4 | v3d | 365 | 0 | 5.0e-05 | 2.9e-11 | 1.3e-05 | 4.3e-15 | 73 |
| 9 | v3 = 3p | 276 | 0 | 6.2e-13 | 1.9e-15 | 2.8e-11 | 3.1e-15 | 264 |
| 9 | 3e | 276 | 0 | 3.9e-06 | 1.3e-12 | 2.0e-07 | 5.6e-15 | 264 |
| 9 | v3d | 276 | 8 | 6.1e-01 | 6.8e-09 | 5.4e-02 | 3.6e-10 | 264 |
| 11 | v3 = 3p | 216 | 0 | 6.9e-15 | 1.7e-15 | 3.8e-15 | 4.8e-15 | 17 |
| 11 | 3e | 216 | 0 | 7.0e-15 | 1.8e-12 | 6.2e-08 | 4.2e-15 | 17 |
| 11 | v3d | 216 | 0 | 7.6e-15 | 7.2e-12 | 8.7e-07 | 8.9e-15 | 17 |

The smallest relative gap at the truncation is $4\times10^{-3}$ (sweep 9); 3e's $3.9\times10^{-6}$ angle only mixes in directions that are negligible in energy, and the truncation error differs from the optimal value at the rounding level.

## Next set of experiments: hybrid routing probe

Based on the table above, the same set of real blocks was used to test "the largest heavy blocks go to the device, the rest into the thread pool" (executed sequentially, device path without tail correction, only as an upper bound on time) and "tall-skinny blocks with 16–47 columns and $m\ge16n$ also go through Cholesky QR2". Sum of whole-move time (relative to 3e with 4 threads):

| Sweep | 3e4 | tall16 | hyb96 | hyb160 | hyb192 | hyb256 | all device |
|---|---|---|---|---|---|---|---|
| 4 | 0.546 | 0.98 | 1.11 | 0.99 | 0.99 | 1.00 | 1.80 |
| 9 | 0.911 | 0.98 | 0.73 | 0.73 | 0.73 | 0.87 | 0.86 |
| 11 | 0.772 | 0.86 | 0.77 | 0.81 | 0.86 | 0.95 | 1.16 |

Converted to a full run: hyb160 saves about 1.5 s (about 5%), tall16 about 0.3–0.5 s, both below the seed fluctuation; hyb would also first need tail correction added to the device path. Not implemented for YC6 D=2400 for now. Block cost grows as $n^3$; at D=3600/4800 the share of device routing will grow, and it is worth re-measuring then.

## Remaining time (after gpu3ge)

- YC6 D=2400 (31.7 s): products (slab, gemm, Lanczos) 16.5–19.3 s, about 55–60%; moves about 10.8 s (factor_all 6.3, assemble 1.9, sketch 1.4); environment 2.3 s. The cheapest improvement within moves is to move $P$ and $U_{c,k}^TC$ back into the thread-pool stage and precompute them fully, which can remove the roughly 1 s assemble increase.
- YC8 D=2400 (about 88 s): slab kernel 39 s, gemm 20 s, Lanczos 15 s, moves 9 s. By measurement the next item is the slab kernel (consistent with the judgement in).

## Not measured

- The gain at D=3600/4800 (higher share of large blocks; the balance between host pool and device routing will shift).
- Full-run comparison with 2 / 8 threads (this node gives only 4 cores; with 4 cores the main thread plus 4 pool threads slightly oversubscribe).
- More seeds for YC8 (the S_z=0 full runs of the two seeds differ by 8.6 s).
- Accuracy and time of the device path after adding tail correction.

## Reproduction

the cluster directory `${EDC_ROOT}/gpu3e_accept/` (`clean/`, `patched/`, `accept/` which is the same set of scripts as `code/`, `res/<job id>/`, `cache/<job id>/`, `dump/4716522/`).

```bash
cd ${EDC_ROOT}/gpu3e_accept
```

```bash
sbatch accept/accept.sbatch
```

```bash
sbatch accept/yc8.sbatch
```

```bash
sbatch accept/probe.sbatch
```

Single run: `EDC_TREE=<clean|patched> python accept/accept_run.py Lx c D nup K version seed out.json [dump=DIR sweeps=4,9,11]`, with version one of `gpu3g | gpu3ge | gpu3gp | gpu3gd | gpu3 | gpu3p | gpu3e | gpu3d | 1slab | 1slabe`. Summary: `python accept/summarise.py res/<job id>`.

| File | Content |
|---|---|
| `yc6_4716522/summary.md` | all YC6 runs, moves breakdown, block-size distribution, per-path time, accuracy |
| `yc6_4716522/run_*.json` / `.log` / `.smi` / `.wall` | per run: summary, per-sweep records, block shapes and routing of each move; nvidia-smi samples; process wall clock |
| `yc6_4716522/blocks.json`, `micro_factor.json`, `test_dmrg_gpu3e.log`, `small_*.json` | real-block analysis, host microbenchmark, unit tests, 18-spin comparison with ED |
| `yc8_4716547/` | YC8 1slab vs pooled(1slab) |
| `probe_4716607/hybrid_probe.json` | hybrid routing probe |
| `code/` | drivers, analysis, job scripts (engine unchanged) |
| `inputs/` | original patch, attachment bundle, sha256, provenance notes |
