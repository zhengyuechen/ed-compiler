# The layout engine's pair kernel on a GPU (2026-12-07)

Question: the pair step, $H_q$ applied to the columns of a layout, is 71 % of a layout product
([2026-12-07_ftlm-layout](../2026-12-07_ftlm-layout/README.md) §5). How much faster can it run, and what limits it?

Setup:
- One H100 80GB, FP64 unless stated. Times are medians of 5 launches (20 for single classes).
- Triangular XXZ $J_z\sum[S^zS^z+\alpha(S^xS^x+S^yS^y)]$:
  - 36 sites (6,0),(0,6), α = 0.6, $N_\uparrow$ = 18: block 0 (real) and block 2 (complex; with `real_form=True` its real
    form);
  - 39 sites (5,2),(-2,7), α = 0.595, $N_\uparrow$ = 20, block 0 (real).
- Kagome Heisenberg, 36 sites (2,2),(-2,4), $N_\uparrow$ = 18, blocks 0 and 1 (complex).
- A class is the set of rows (words of the pair's two parts) with one number of up spins. It is stored as rows × $M$
  columns, columns adjacent in memory. On the 36-site triangular blocks the largest classes have $M$ = 12–16 and 36 bonds
  per pair; on the 39-site block $M$ = 19–28 and 39 bonds; on kagome $M$ = 40 and 24 bonds.

Scripts:
- `bench/glayout_pairsh_ab.py`: the variants of §1, every class of a block.
- `bench/glayout_pair_profile.py`: §2–3, the largest class.
- `bench/glayout_unroll_check.py`: §4, whole products.

## 1. Variants of the pair kernel

The engine's kernel runs one thread per entry. For every bond of the pair it tests whether the bond flips the row's
word, finds the row of the flipped word (two table lookups) and gathers that row's entry in the same column.

Pair step of a whole block (ms):

| Block | Engine | Shared flips, block | Shared flips, warp | Branchless | Unrolled | Two columns | Stored table (ELL) |
|---|---|---|---|---|---|---|---|
| 36 real FP64 | 6.25 | 8.55 | 8.29 | 6.37 | 5.10 | — | 4.64 |
| 36 complex FP64 | 6.42 | 9.79 | 9.52 | 7.22 | 6.46 | — | 6.51 |
| 36 real FP32 | 5.93 | 7.66 | 7.54 | 6.54 | 4.90 | — | 4.04 |
| 36 complex FP32 | 6.77 | 8.50 | 8.67 | 7.13 | 5.54 | — | 4.78 |
| 36 real form FP64 | 5.72 | 9.42 | 9.58 | 6.34 | 5.74 | — | — |
| 39 real FP64 | 72.0 | 79.2 | 97.4 | 70.1 | 57.5 | — | 51.9 |

*The two-column kernel was measured on the largest classes only (§3). The ELL column is the stored neighbour table of
the night run (`bench/glayout_pair_ab.py`; 1.19 GiB at 36 sites, 8.7 GiB at 39).*

**Shared flips, block** (jobs 4881517, 4881518):
- A thread block takes up to 64 consecutive rows. One warp per row finds the flipping bonds with a ballot and stores
  their rows and couplings in shared memory; then every thread streams the block's entries.
- Bit-identical to the engine's kernel, and slower: the block waits for the serial flip phase.

**Shared flips, warp** (4881594):
- A warp holds whole rows and keeps the flips in its own region of shared memory, with no block barrier.
- Slower again: with $M$ = 12–28 a warp holds one or two rows, so lanes idle; and the loop over the flip mask serialises
  the gathers.

**Branchless** (4881616): every bond reads an entry (the own row when it does not flip, with coefficient 0), so warps
that straddle rows do not diverge. No gain.

**Unrolled** (4881616): the engine's kernel with the bond count fixed at compile time and `#pragma unroll`.
- 1.21–1.25× on real blocks and on FP32.
- No gain on complex FP64 blocks.

## 2. What limits it

The largest class of each block (`bench/glayout_pair_profile.py`; jobs 4881660, 4881690, 4881695). "Local" is the
unrolled kernel with every neighbour row replaced by a row within 8 of the entry's own row: the same instructions, but
every gather is cache-resident. "Copy" is a device-to-device copy of the class.

| Class | Engine | Unrolled | Local | Copy |
|---|---|---|---|---|
| 36 complex FP64, M 16, 2.70e6 rows | 2.37 | 2.40 | 2.18 | 0.47 |
| 36 real FP64, M 16 | 2.32 | 1.87 | 2.03 | 0.24 |
| 36 real form FP64, M 12 | 1.92 | 1.93 | 1.74 | – |
| 39 real FP64, M 28, 1.04e7 rows | 18.7 | 14.8 | 14.4 | 1.54 |
| kagome complex FP64, M 40 | 4.85 | 4.87 | 3.20 | – |

*Times in ms.*

- On the triangular blocks, perfect locality gains at most 11 % (the real FP64 class is even slower, from the extra
  arithmetic of the substitution). The kernel is not limited by DRAM traffic or by the order of the rows; reordering rows
  for locality would not help.
- A complex FP64 entry gathers about 19 entries of 16 B. 43 million entries in 2.2 ms means about 6 TB/s of gathered
  bytes: an effective rate from the measured time and the data volume, above the 3.35 TB/s of the card's HBM3, so most
  gathers are served from the caches.
- Real entries gather half the bytes. There the instructions around the gathers (bond tests, lookups, one 8 B load per
  gather) set the time.
- Kagome ($M$ = 40, 24 bonds) is the exception: locality would gain 1.5×.

## 3. Two columns per thread

When $M$ is even, one thread computes two adjacent columns of a row.
- It runs the bond loop once for both.
- On real blocks it loads both entries of a neighbour row with one 16 B load (`double2`/`float2`).
- On complex blocks it uses two loads.
- The sums run in the same order as in the engine's kernel, so the results are bit-identical.

| Class | Unrolled | Two columns | Gain |
|---|---|---|---|
| 36 real FP64, M 16 | 1.87 | 1.24 | 1.51× |
| 36 real FP32, M 16 | 1.81 | 1.16 | 1.56× |
| 39 real FP64, M 28 | 14.8 | 10.5 | 1.40× |
| 36 complex FP64, M 16 | 2.38 | 2.11 | 1.13× |
| 36 complex FP32, M 16 | 2.02 | 1.41 | 1.43× |
| 36 real form FP64, M 12 | 1.93 | 1.61 | 1.20× |
| kagome complex FP64, M 40 | 4.87 | 4.60 | 1.06× |

*Times in ms. `restrict`-qualified pointers alone gave nothing (2.39 against 2.40 ms, complex FP64).*

## 4. In the engine

`LayoutEngine(pair_unroll=True)` is now the default.
- The GPU pair kernel is compiled once per bond count, with the loop unrolled.
- Classes with an even $M$ run two columns per thread; odd $M$ runs one.
- `pair_unroll=False` (or more than 64 bonds per pair) gives the earlier kernel.
- The CPU path is unchanged.

Whole products, best of 6 (job 4881709):

| Block | dim | `pair_unroll=False` | `True` | Gain |
|---|---|---|---|---|
| triangular 36, block 0, real FP64 | 2.10e7 | 8.78 ms | 5.94 ms | 1.48× |
| triangular 36, block 2, complex FP64 | 2.10e7 | 10.39 | 9.49 | 1.09× |
| same block, real form | 1.05e7 | 8.42 | 8.06 | 1.04× |
| triangular 36, block 0, real FP32 | 2.10e7 | 7.56 | 4.80 | 1.58× |
| triangular 36, block 2, complex FP32 | 2.10e7 | 9.30 | 6.40 | 1.45× |
| triangular 39, block 0, real FP64 | 2.95e8 | 107.1 | 82.7 | 1.30× |
| kagome 36, blocks 0 and 1, complex FP64 | 1.89e8 | 66.7 | 66.0 | 1.01× |

- Every product is bit-identical to the earlier kernel, and the ground-state energies of a Lanczos run agree to the last
  digit.
- `tests/test_glayout.py gpu` compares the two kernels on every block of five clusters; `tests/test_thermo_engine.py`
  passes.

Whole FTLM run (36 sites, `--engine auto --seed 1 --real-form`, the run of
[2026-12-07_ftlm-layout](../2026-12-07_ftlm-layout/README.md) §6; job 4881739 against 4879775):

- All 400 block records are identical: the same Lanczos coefficients on the 294 Lanczos blocks, and the same dense
  spectra.
- Block time 1,844 → 1,732 s (1.065×); wall time 30:54 → 29:05.
- By block type:
  - 54 real layout blocks: 407 → 326 s (1.25×);
  - 137 real-form blocks: 1,155 → 1,121 s (1.03×);
  - SubEngine blocks: unchanged.
- The whole run gains little because the real-form blocks, stored as complex numbers, dominate it.

## Not done

- Four columns per thread, and two columns for classes with odd $M$ (39 sites has $M$ = 19).
- Locality for kagome, where §2 shows a 1.5× margin.
- FP32 vectors for full-sector FTLM were tried and rejected (27 sites, same start vectors rounded). At $h$ = 0 they
  agree within the sampling spread, but at $h$ = 1 and 2 and low $T$ they are off by up to 0.04 in $C$ per site, 15–30
  times the half-split error. On the small 27-site blocks they were also 2.2× slower. FTLM stays FP64.
