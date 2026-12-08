# CPU regressions after the CPU optimisation pass: causes and fixes (2026-12-07)

The same-machine rerun of 2026-12-07 ([2026-12-07_outside-codes-rerun](../2026-12-07_outside-codes-rerun/README.md))
found two CPU products slower than before the CPU optimisation pass (commit 682eb97): the one-thread stored product of
`edc.Engine` by 1.7×, and the 64-thread stored product of `edc_sub` (now `edc.ed.sub`) by 16 % with column blocks off.
Two defaults of the same period were also wrong: the CPU layer DMRG ran its compiled loops on one thread unless
`OPENBLAS_NUM_THREADS=1` was set, and the automatic memory choices planned with the physical memory of the node, not
with the memory of the job.

**Setup.** One exclusive node with two Xeon Gold 6548Y+ (64 cores, four NUMA domains of 16 cores), gcc `-O3
-march=native`, OpenBLAS from the SciPy wheel (pthreads). Codes compared within one job on one node: nodes of this type
differ by up to 1.5× in absolute speed, and the default first-touch page placement alone changes a 64-thread run by up
to ±25 % between runs of the same code. "Before" is 0112d39, the parent of 682eb97. 1 GiB = 2^30 bytes.

## 1. One-thread stored product: the non-temporal prefetch

`edc.Engine`, stored connections, one thread pinned to one core, 24-spin kagome YC6 cylinder, S_z = 0 sector
(dimension 2,704,156, 247 MiB table); one product, and the Lanczos run to the ground state (112 products).

| Code | One product | Lanczos |
|---|---|---|
| before (0112d39) | 42.4 ms | 5.68 s |
| 682eb97 | 72.7 ms | 8.31 s |
| main before the fix | 72.2 ms | 8.32 s |
| without the prefetch | 47.1 ms | 5.48 s |
| without the prefetch, prefetch hint T0 instead | 59.0 ms | 7.24 s |
| without the prefetch, transparent huge pages off | 47.1 ms | 5.48 s |

The CPU pass added `__builtin_prefetch(x + 12 entries ahead, 0, 0)` to the gather loops of the stored products. Hint 0
is `prefetchnta`: the gathered vector entries are fetched past the caches they are reused from. Without it the
product is 1.5× faster and the Lanczos run is faster than before the pass (the fused vector reductions of the pass stay).
The remaining 47.1 against 42.4 ms of the single product is code placement, not code: the inner loop is identical, but
its compare-and-branch pair crosses a 64-byte line. `-falign-loops=32` or `=64` gives 42.1 ms; the Lanczos run, whose
fused product is a different loop, moves by 1–2 % only (5.48 → 5.37–5.43 s), so the compiler flags are unchanged.

64 threads, `edc.Engine` ring of 36 spins with translations, stored (dimension 252,088,496): 0.545 → 0.508 s per
Lanczos step without the prefetch on one node; no difference on another.

## 2. 64-thread `edc.ed.sub` stored product: the row split

Kagome 36 (cell vectors (2,2), (−2,4)), Γ, trivial irrep of the space group, S_z = 0 (dimension 63,044,766), stored
table (12.8 GB), 64 threads (`OMP_PLACES=cores`, `OMP_PROC_BIND=spread`); Lanczos to the ground state (145 steps).
Each node's rows come from one job:

| Node | Code | Per Lanczos step | One product | Peak memory |
|---|---|---|---|---|
| 1 | before (0112d39) | 0.295 s | 0.278 s | 13.45 GiB |
| 1 | main before the fix (column blocks of 64 MiB, the default) | 0.306–0.312 s | 0.255–0.261 s | 27.24 GiB |
| 1 | main before the fix, column blocks off | 0.457 s | 0.518 s | 13.57 GiB |
| 2 | before (0112d39) | 0.295 / 0.241 s | 0.278 / 0.280 s | 13.45 GiB |
| 2 | main without the prefetch, column blocks off | 0.345 / 0.344 s | 0.369 / 0.368 s | 13.57 GiB |
| 2 | ... and rows on `schedule(dynamic, 1024)` again | 0.307 / 0.311 s | 0.290 / 0.294 s | 13.57 GiB |
| 2 | ... and the table fill on dynamic rows again (this fix) | 0.297 / 0.298 s | 0.281 / 0.283 s | 13.57 GiB |
| 3 | before (0112d39) | 0.465 / 0.445 s | 0.320 / 0.323 s | 13.45 GiB |
| 3 | this fix | 0.460 / 0.439 s | 0.320 / 0.316 s | 13.57 GiB |

Energies equal in every run (−15.781555118975). The pass had replaced the dynamic row schedule by a static split into
equal numbers of stored entries per thread (`split_rows`); with dynamic rows the product is 1.27× faster. Replacing
the 1/sqrt table by a division changes nothing (0.344 s per step, static split). The two values of "before" on node 2
(0.295 and 0.241 s) are the page placement of section 6.

**Several vectors at once** (R = 4 interleaved vectors, one product): node 5, before 0.613 s, main 0.940 s, dynamic
rows without the prefetch 0.843 s; node 2, before 0.675 / 0.726 s, dynamic rows 0.831 / 0.828 s (the table fill on
dynamic rows as well: 0.835 / 0.839 s). The rest of this gap is page placement (section 6).

**Column blocks** (`EDC_SUB_COLBLOCK_MIB`, on by default with 64 MiB since 682eb97). With dynamic rows and no
prefetch, 64 MiB blocks make one product 13 % faster on node 5 (0.252 against 0.289 s) and the R = 4 product faster
(0.698 against 0.843 s), but not the Lanczos run (45.4 / 45.8 against 44.8 / 44.2 s for 145 steps): every block
re-reads and re-writes the output vector. They add 2.5–3 s of set-up, the table grows from 12.8 to 16.8 GB, and the
peak memory doubles (13.6 → 27.2 GiB: the full and the blocked table coexist while the blocks are built). On node 3
they made the Lanczos step 1.6× slower (0.737 against 0.439–0.460 s). They are now off by default.

## 3. CPU layer DMRG: threads

`edc.dmrg.layer` runs the blocks of every contraction on the OpenMP threads of its compiled library, and each thread
calls `dgemm` on its own block. A multi-threaded BLAS inside oversubscribes the cores; its threads also keep spinning
after the small factorisations and products that Python runs between the calls. The library therefore fell back to
one thread whenever `OPENBLAS_NUM_THREADS` was not 1, and with `EDC_DMRG_THREADS` set but a multi-threaded BLAS it
oversubscribed. 51-spin kagome YC6 cylinder, S_z = 0, D = 1000, two warm-up and two closing sweeps, 64 cores:

| Environment | Before the fix | After the fix |
|---|---|---|
| `EDC_DMRG_THREADS=64 OPENBLAS_NUM_THREADS=1` (the setting the benchmarks used) | 39.3 / 39.5 s (node 5); 40.1 / 40.6 s (node 1) | 40.0 / 40.0 s (node 1) |
| nothing set | compiled loops on one thread, BLAS on 64 (as the next row) | 39.7 / 39.6 s (node 1) |
| `OMP_NUM_THREADS=64` | more than 200 s (node 5) | same as above (node 3, below) |
| `EDC_DMRG_THREADS=64` | more than 200 s (node 5): oversubscribed | same as above (node 3, below) |

Energies equal in every run (−22.628981513039). On node 3 the four settings of the right column took 144.6–145.0 s
alike: that node runs this DMRG 3.6× slower than node 1 (and the `edc.ed.sub` and `edc.Engine` runs 1.4–1.5×).
`OMP_PLACES=cores OMP_PROC_BIND=spread` gives 37.5 s on node 1 (−6 %). Very small problems pay for the extra threads:
two DMRG tests that repeat many solves of a 10-spin cylinder take 11.5–11.9 s instead of 7.3–7.5 s with 16 threads.

Now the compiled loops take `EDC_DMRG_THREADS`, else `OMP_NUM_THREADS`, else the CPUs the process may run on, and
every BLAS library of the process (NumPy's and SciPy's may be two) is held at one thread during each sweep and each
call of the compiled library (`threadpoolctl`, now a dependency; the earlier counts are restored after). Without
`threadpoolctl` the loops stay on one thread unless the environment asks otherwise, with a warning.

## 4. Memory budgets

The stored/table modes of `edc.ed.sub`, their chunk sizes, the vector count K of the execution plan, the scan driver
and the FTLM driver sized themselves from the physical memory of the node. In a batch job with less memory than the
node they could choose a mode for which the job is killed. `edc.host_memory()` is the smallest of the physical
memory, the cgroup limit (v1, or v2 on the process's group and its parents) and the Slurm allocation
(`SLURM_MEM_PER_NODE`, or `SLURM_MEM_PER_CPU` times the CPUs on the node). In a job with `--mem=7G` it returns 7.0 GiB
from either source. Kagome 36d with `stored='auto'` (12.8 GB table) in a `--mem=12G` job, 16 threads: before the fix
the engine built the table and the job was killed for memory after 64 s (12.0 GiB resident); now it keeps the
products on the fly (peak 1.86 GiB, 9.75 s per product) and finishes. The budget is still half of that memory minus
three vectors, so a job whose memory would just hold the table also runs on the fly.

## 5. Not changed

- Transparent huge pages: no consistent effect (one-thread product 47.05–47.08 ms with and without; `edc.ed.sub`
  within the run-to-run spread; the R = 4 product perhaps 8 % slower with the hint, within the spread).
- The table fill on a static split against dynamic rows: 3 % in the single product, nothing in the R = 4 product; back
  on dynamic rows as before the pass.

## 6. Open: page placement on nodes with several NUMA domains

Under `numactl --interleave=all` the same `edc.ed.sub` runs are faster, and the before/after differences vanish
("after": dynamic rows, no prefetch, column blocks off; each node one job):

| Node | Quantity | Before, first touch | After, first touch | Before, interleaved | After, interleaved |
|---|---|---|---|---|---|
| 4 | Lanczos, 145 steps | 42.6 / 34.0 / 34.6 s | 44.5 / 44.8 / 44.2 s | 30.6 / 30.6 / 30.6 s | 30.5 / 30.6 / 30.5 s |
| 2 | one product | 0.287 s | 0.294–0.298 s | 0.169 s | 0.170 s |
| 2 | R = 4 product | 0.675 / 0.726 s | 0.831 / 0.828 s | 0.376 / 0.376 s | 0.375 / 0.376 s |
| 3 | per Lanczos step | 0.465 / 0.445 s | 0.460 / 0.439 s | 0.396 s | 0.392 s |
| 3 | one product | 0.320 / 0.323 s | 0.320 / 0.316 s | 0.238 s | 0.237 s |

The single-threaded NumPy start vector puts the whole input vector on one domain; the table and the later vectors are
placed by whichever thread touches them first. `edc.Engine` (ring 36, 0.719 against 0.716 s per step) and the layer
DMRG (145.1 against 144.8 s) do not change under interleaving. A placement policy in the code (interleaved table and
input vector, or a parallel first touch) is not implemented yet.

## Fixes

| Commit | Change |
|---|---|
| 59cff2a | no non-temporal prefetch in the stored CPU products (`edc`, `edc.ed.sub`) |
| 867526a | `edc.host_memory()`; the five memory budgets use it |
| 9551b04 | `edc.ed.sub` CPU products and table fill on dynamic rows; column blocks opt-in |
| 68ae3dd | CPU layer DMRG: threads from the environment, one-thread BLAS during sweeps and calls |

Tests: the CPU regression list (`bench/regression.py`, 16 threads) on 68ae3dd passes 65 of 81 checks against 62 of 79
on the tree before the fixes: the two new checks (`test_dmrg_threads`, `test_host_memory`) and
`test_dmrg_grouped_states` (broken by the package move, fixed in fd87595) pass in addition; the 16 failing checks
need a GPU and fail alike in both runs. Times that changed by more than 15 %: `test_dmrg` 256 → 115 s,
`test_dmrg_mirror` 521 → 419 s, `test_dmrg_states` 11.6 → 7.5 s, `test_replay` 103 → 84 s, the two small DMRG tests
above, `test_hubbard` 33.5 → 39.5 s (the two runs were on different nodes). Stored-table and batched-product tests also
pass with forced column blocks.
