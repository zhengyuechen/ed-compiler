# Full-sector FTLM with the layout engine (2026-12-07)

Question: the finite-temperature Lanczos runs over all $S_z$ sectors of the triangular XXZ model (`bench/thermo_run.py`)
used `edc_sub.SubEngine` for every block. Would `edc_glayout.LayoutEngine` be faster, on which blocks, and does it give
the same thermodynamics? The occasion is a 39-site cluster (5,2),(-2,7), whose largest blocks hold 1.77e9 states.

One H100 80GB per run, FP64 vectors unless stated. Model $H=J_z\sum[S^zS^z+\alpha(S^xS^x+S^yS^y)]$, nearest
neighbours, field along z. Raw outputs of the probes: `data/raw_logs.txt`.

## Changes to `bench/thermo_run.py`

| Option | Meaning |
|---|---|
| `--engine sub\|layout\|auto` | `auto` (and `layout`) build a `LayoutEngine` for blocks above `--layout-min` (default 2e6) estimated states; `auto` falls back to `SubEngine` where the cluster has no sublattice layout. Blocks at or below `--dense` stay dense. |
| `--seed S` | start vectors from another stream (0 reproduces earlier runs) |
| `--real-form` | the layout engine holds a complex block in its real form where the block has one (`real_form=True`). The start vector is projected into the real space. The record's `dim` is the block's level count, 2 rows − self-conjugate rows (`rows` keeps the number of stored rows). |
| `--deadline-seconds D` | a block is skipped if, at the slowest rate per state and chain measured so far on large blocks (this run or read back from the output), it would end later than D seconds after the start. The first block of a run always starts. |

Layout-engine chains run one at a time. On a GPU the engine's "batched" product repeats the single-vector product
through column copies, which cost 11–17 % on 36-site blocks (§3).

## 1. Speed on single blocks

**39 sites, $N_\uparrow=20$, block 0** ($k=0$, real, dim 294,559,576; jobs 4879459, 4879705):

| Engine | Vectors per product | Time per vector | ns per state | Set-up | Device pool |
|---|---|---|---|---|---|
| SubEngine, on the fly, FP64 | 2 | 0.843 s | 2.86 | 26 s | 24.3 GiB |
| SubEngine, on the fly, FP64 | 4 | 0.433 s | 1.47 | 49 s | 46.3 GiB |
| SubEngine, on the fly, FP64 | 8 | does not fit in 80 GB | | | |
| SubEngine, on the fly, FP32 | 4 | 0.433 s | 1.47 | 26 s | 37.5 GiB |
| SubEngine, on the fly, FP16 storage | 8 | 0.227 s | 0.77 | 46 s | 63.9 GiB |
| LayoutEngine (table, table), FP64 | 1 | **0.107 s** | 0.36 | 12 s | 38.9 GiB |
| LayoutEngine (table, table), FP32 | 1 | 0.092 s | 0.31 | 11 s | 30.3 GiB |

- The SubEngine on-the-fly product takes about the same time for 2, 4 or 8 vectors (1.69–1.82 s), so its time per
  vector falls with the number of vectors that fit. `thermo_run.py` takes as many as fit: 4 here.
- Against that path the layout engine is **4.0×** faster in FP64. FP32 storage gains another 14 %, which was not taken.

**39 sites, $N_\uparrow=20$, block 6** ($k\neq0$, complex, dim 1,767,263,190; job 4879698). This is the largest
block, and there are six like it:

| Form | Rows | Product | ns per state | Engine + two vectors |
|---|---|---|---|---|
| LayoutEngine (fly, scatter), complex | 1,767,263,190 | 0.993 s | 0.56 | 63.7 GiB |
| LayoutEngine (fly, scatter), real form | 883,677,784 | 0.646 s | 0.73 per row | 36.7 GiB |

- The tables of this block do not fit, so the engine computes rows and codes in the kernel (`expand='fly'`) and
  scatters the result.
- In the FTLM run each of the six blocks took 1404–1406 s (8 chains × 160 steps).
- The real form (`real_form=True`) gives 1.54× and half the memory; `thermo_run.py --real-form` uses it (§6).

## 2. Whole runs

**27 sites** (3,3),(-3,6), α = 0.6, all 238 blocks (130 by Lanczos):

| Run | Set-up, sum over blocks | Lanczos, sum | Job wall time |
|---|---|---|---|
| SubEngine (stored connectivity), current main (4879565) | 441 s | 79 s | 8 min 47 s |
| LayoutEngine, cold compile cache (4879512) | 106 s | 42 s | 2 min 44 s |
| LayoutEngine, warm compile cache (4879566) | 14 s | 41 s | 1 min 03 s |

Per block, the stored SubEngine is faster: 0.3 s against 0.6 s of Lanczos on the largest blocks (dim 3.7e5). It
spends about 5 s per block building its stored connectivity, which the layout engine does not need.

**36 sites** (6,0),(0,6), α = 0.6, per block. The SubEngine column is the production run: stored connectivity where it
fits, otherwise on the fly with as many vectors as fit. The layout column is run 4879513, `--engine auto`.

| Block ($N_\uparrow$, index) | dim | R | SubEngine | LayoutEngine |
|---|---|---|---|---|
| (19, 16) complex | 238,819,350 | 4 | 136 s (on the fly, 4 vectors) | 83 s |
| (20, 16) complex | 202,995,232 | 2 | 99 s (on the fly, 2 vectors) | 35 s |
| (18, 16) complex | 63,036,720 | 8 | 34 s (stored) | 46 s |
| (18, 24) real | 31,516,414 | 8 | 13 s (stored) | 24 s |
| (18, 33) complex | 126,046,498 | 8 | 4,170 s (stored, first of its kind) | 91 s |
| (18, 17) complex | 63,025,758 | 8 | 1,953 s (stored, first of its kind) | 46 s |

(Times are set-up plus Lanczos.)

- With a warm compile cache the stored SubEngine beats the layout engine on every block it can store, by 1.1–2.7×.
- The layout engine wins on blocks too large to store, by 1.6–2.9×.
- The production SubEngine total (23,580 s summed over blocks) is dominated by 13 blocks of 570–4,170 s each (21,424 s of it).
  These have the same size as blocks that took 9–30 s, and are the first of their kind with a cold compile cache.
- Whole run, summed over 400 blocks:

  | Run | Total |
  |---|---|
  | Production SubEngine | 23,580 s |
  | Same, each block at the fastest time of a block of its sector, size and type | 16,423 s |
  | `--engine auto`, one card (191 layout and 209 SubEngine blocks; job wall time 51 min) | **3,045 s** |
  | The faster engine on every block | 2,087 s |

  The middle row is a lower bound only where a block has a fast twin, because some sizes were slow every time.
- Against the production run, `auto` is 7.7× faster. A rule that picked the faster engine per block would gain another
  1.46×.

## 3. One chain at a time

36 sites, $N_\uparrow=18$, five blocks (4879678 against the same blocks in 4879513):

| Block | dim | 8 chains through column copies | one chain at a time |
|---|---|---|---|
| 32 | 126,039,218 | 92.3 s | 77.1 s |
| 18 | 63,019,758 | 45.8 s | 38.3 s |
| 36 | 42,018,826 | 29.4 s | 24.5 s |
| 24 | 31,516,414 | 24.3 s | 21.6 s |
| 4 | 20,987,854 | 18.3 s | 15.8 s |

## 4. Same thermodynamics

27 sites, α = 0.6: the production SubEngine file, a SubEngine run with `--seed 1`, the layout run, and a layout run with
`--seed 1`.

- Every block has the same dimension and multiplicity in all four runs.
- The lowest level per $M$ agrees to 1.3e-13, and $\ln W/N=\ln 2$ in every run.
- RMS differences of $C$ per site over $T/J_z$ = 0.1–2:

| Pair | $h=0$ | $h=1$ | $h=2$ | $h=3.5$ |
|---|---|---|---|---|
| SubEngine vs SubEngine, other seed | 1.9e-3 | 3.1e-3 | 3.0e-3 | 4.3e-4 |
| layout vs layout, other seed | 1.3e-3 | 1.3e-3 | 6.2e-4 | 2.5e-4 |
| SubEngine vs layout | 0.9e-3 | 1.1e-3 | 2.1e-3 | 2.2e-4 |
| SubEngine vs layout, other seed | 0.7e-3 | 0.6e-3 | 1.8e-3 | 1.8e-4 |

The engines differ from each other by no more than each differs from itself with other start vectors.

36 sites, production SubEngine against `--engine auto`:

- Lowest level per $M$ equal to 1.6e-14, and $\ln W/N=\ln 2$ in both runs.
- RMS (max) difference of $C$ per site over $T/J_z$ = 0.1–2: $h=0$ 1.7e-3 (4.1e-3); $h=1$ 4.6e-3 (1.3e-2);
  $h=2$ 1.5e-3 (4.9e-3); $h=3.5$ 1.7e-5 (3.9e-5).
- A second `auto` run with other start vectors (job 4879734) agrees with the production run to 8.5e-4 RMS at $h=1$, and
  differs from the first `auto` run by 4.8e-3 (max 1.4e-2). The first `auto` run is a sampling outlier at $h=1$, not
  an engine difference. One FTLM run can be off by about 1e-2 in $C$ at some $(T, h)$ at 36 sites.
- The second run (layout chains one at a time, warmer compile cache): 232 s set-up + 2,136 s Lanczos = 2,368 s,
  job wall time 39 min 38 s, against 3,045 s and 51 min for the first.

The half-split error of `thermo_post.py` (even against odd chains) is 2–3× smaller than this run-to-run spread where a
sector has only $R=2$ chains. Taken at face value it made the engine differences look like 100–500 standard deviations.

## 5. Where a layout product spends its time

36 sites, $N_\uparrow=18$, block 0 (real, dim 21,031,103; job 4879610): one product takes 8.8 ms.

| Kernel | Time | Share |
|---|---|---|
| expand | 1.5 ms | 17 % |
| pair | 6.3 ms | 71 % |
| fold | 1.1 ms | 12 % |

**Batch of 8 interleaved vectors** (`bench/glayout_batch_ab.py`, prototype outside the engine). One gather reads 8
adjacent numbers, and each table is read once for all 8 vectors.

- Gain per vector: 1.21× (real) and 1.10× (complex) with 8 vectors.
- With 2 vectors it is 0.94×; with 1 it is 0.68×, because the fold writes are strided.
- The results are bit-identical.
- The gain comes only from expand and fold. On 39 sites at most 2 vectors fit, so this was not taken.

**Pair kernel with a stored neighbour table** (`bench/glayout_pair_ab.py`; ELL layout, i.e. the rows each row reaches,
stored per class):

| Block | Engine's pair kernel | Stored table | Ratio | Table |
|---|---|---|---|---|
| 36, real, FP64 | 6.22 ms | 4.64 ms | 1.34× | 1.19 GiB |
| 36, complex, FP64 | 6.39 ms | 6.51 ms | 0.98× | 1.19 GiB |
| 36, real, FP32 | 5.88 ms | 4.04 ms | 1.46× | 1.19 GiB |
| 36, complex, FP32 | 6.74 ms | 4.78 ms | 1.41× | 1.19 GiB |
| 39 (nup 20, block 0), real, FP64 | 71.8 ms | 51.9 ms | 1.38× | 8.7 GiB |

The results agree to 2e-16 in FP64.

- The engine's pair kernel is limited by its per-entry bond loop: the 16–28 threads of one row repeat the same bit tests
  and row lookups.
- With that work removed, real blocks are limited by the neighbour gathers (about 18 per entry), and complex FP64 blocks
  were already bandwidth-bound.
- On real blocks this is about 1.2× per product. Not integrated, because of the table memory at 39 sites.

## 6. Real form for complex blocks

A complex block whose character is mapped onto itself by complex conjugation times a lattice operation can be held as a
real space. It has the same levels, half the stored numbers, and half the memory.

- **FTLM weights.** A random vector in that real space, normalised in the real inner product $\mathrm{Re}\langle x|y\rangle$,
  estimates the trace over the block's levels. The weight of a chain is therefore (levels) × |first component|², with
  levels = 2 rows − self-conjugate rows.
- **12 sites, CPU** (`tests/test_thermo_engine.py`; 54 blocks in real form): same blocks and multiplicities, lowest
  levels to 1e-9, and $\ln W/N=\ln 2$ to 1e-12.
- **27 sites, H100** (job 4879759; 116 of 130 Lanczos blocks in real form):
  - lowest level per $M$ equal to the production run to 1.3e-13;
  - $\ln W/N=\ln 2$ exactly without the converged-level correction;
  - $C$ within the run-to-run spread of §4 (RMS against the production run 1.7e-3 at $h=0$, 5.1e-4 at $h=1$);
  - Lanczos time summed over blocks 37.0 s against 41.2 s (blocks are small).
- **36 sites, H100** (`--engine auto --seed 1 --real-form`, job 4879775, against the same run without real form,
  4879734):
  - lowest level per $M$ equal to the production run to 2.1e-14, and $\ln W/N=\ln 2$ exactly;
  - $C$ within the run-to-run spread (RMS against the production run 3.6e-4 at $h=0$, 1.4e-3 at $h=1$, 2.6e-3 at $h=2$);
  - 137 blocks in real form: 1,327 s against 1,852 s (1.40×), and the largest blocks 1.55–1.70× (dim 238,819,350: 42.1
    against 71.6 s);
  - whole run 1,844 s of block time, job wall time 30 min 54 s, against 2,368 s and 39 min 38 s.

Against the production SubEngine run (23,580 s), the 36-site run with `--engine auto --real-form` takes 1,844 s, 12.8×
less.

## Not done

- **Pair kernel with the flips of a row computed once and shared across its columns:** the ELL gain without the table.
- **Engine choice for repeated runs:** with a warm compile cache, a stored SubEngine is the faster choice for blocks
  it can store. `auto` does not yet look at that.
