# su2ed on CPUs: the same plan, a compiler-generated executor (2026-12-02)

su2ed (SU(2) x momentum exact diagonalisation of the kagome Heisenberg model, three sublattice parts coupled to total
spin S) runs on GPUs as grouped cuBLAS GEMMs.  This round runs the same plan on one CPU node.  The executor is C with
OpenMP generated and compiled at run time through `edc.compile_source`; GEMMs that are not specialised go to the ILP64
OpenBLAS bundled with NumPy (one BLAS thread per OpenMP thread).  Code: `explore/su2ed/su2ed_cpu.py` (branch su2ed-dist).

Hardware: one node of the cluster, 2 x Xeon Gold 6548Y+ (Emerald Rapids), 64 cores, memory interleaved over both
sockets (`numactl --interleave=all`), 64 OpenMP threads.  Clusters: 36d = (2,2),(-2,4), 42b = (2,3),(-4,1); Gamma.

## 1. Steps and product times (seconds per product H x)

| Step | 36d S=0 (dim 39,815,544) | 36d S=1 (dim 107,457,768) | 42b S=0 (dim 1,747,565,316) | job |
|---|---|---|---|---|
| First version: every GEMM through OpenBLAS | 5.1358 | about 5.4 | 72.7995 | 4814396 |
| Inline loops for GEMMs with m n k <= 262144 | 1.28 | 5.02 | 71.6 | 4814709, 4814844 |
| Fused steps: per step, tasks = connected components of "T block -> output block"; a task runs its stage-1 GEMMs and then the stage-2 GEMMs that read them, outputs written by one thread | 0.94 | 3.63 | | 4815311, 4815372 |
| Transposed reduced matrices: stage 2 rewritten as NN GEMMs on A^T copies made at plan time | 0.687 | 2.553 | 49.15 | 4815402, 4815403 |
| Plan-specialised kernels (below) | 0.5545 | 1.6351 | 57.19 (off: 56.01) | 4815938 |
| Output tiles of about 256 KB take all their contributions in turn | 0.556 | 1.654 | 48.01 (off: 52.17) | 4816129 |
| Kernel rows padded to whole vectors | 0.5473 | 1.5511 | 51.83 (off: 50.77) | 4817132 |

The 42b column varies by 5-10 % between jobs on the same node type (49.1-52.4 s for the same code); 42b is partly
bound by memory bandwidth (64 / 32 threads: 52.37 / 77.56 s, job 4816057).  Parallel efficiency of the fused product
(busy seconds of all threads / (threads x wall seconds)): 0.967 (36d S=0), 0.968 (36d S=1), 0.999 (42b) (job 4816576).

**Plan-specialised kernels.**  After transposition every GEMM is NN.  The plan's GEMMs are grouped by the dimensions
that are small and repeat: (m, k) for stage 2 (n at run time) and (n, k) for stage 1 (m at run time).  The classes
with most flops, up to 97 % of the flops or 240 kernels, get one generated C function each with those dimensions as
compile-time constants (GCC vector extensions, 8 doubles):
- stage 2, (m, k) constant: alpha A packed with rows padded by zeros to whole vectors; register blocks of all V row
  vectors x JW columns of C with V JW <= 24 accumulators; per k step V vector loads, JW broadcasts, V JW FMAs;
- stage 1, (n, k) constant: alpha B packed; register blocks of 16 rows x up to 12 columns (columns split evenly).
The kernel table is compiled once per plan source (36d: 146 kernels, 3.6 s; 42b: 83 kernels) and cached.  Tests:
`check_kgen.py` (182 kernels, 6006 cases incl. leading dimensions larger than the matrices and beta 0 / 1 / 0.5,
worst relative error 1.5e-15); engine against the host prototype (`check_cpu.py`, 12 and 24 sites, S 0-3, all
modes incl. 8-column tiles, worst 9.0e-16).  Coverage 97 / 99.5 / 100 % gives 0.555 / 0.552 / 0.550 s on 36d S=0
(job 4816466).

## 2. Ground states (same node)

| Run | per step | ground state in all | memory | E0 | job |
|---|---|---|---|---|---|
| su2ed CPU, 36d S=0 Gamma, dim 39,815,544, current builder | 0.548 s | 156 s (set-up 3.8 s, 265 steps 151.8 s) | 3.5 GB | -15.781555118985207 | 4819264 |
| su2ed CPU, same, before the plan-builder change | 0.555 s | 177 s (set-up 13.5 s, 279 steps 159.6 s) | 3.48 GB | -15.78155511898697 | 4816056 |
| su2ed CPU, first version | 5.14 s | 1463 s (278 steps 1448.9 s) | 3.32 GB | -15.781555118987491 | 4814396 |
| S_z engine (edc_sub), same block as XDiag (36d S_z=0, space group A1, no spin flip, dim 63,044,766), stored table (12.8 GB) | 0.236 s | 39 s (set-up 4.5 s, 145 steps 34.2 s) | 13.5 GB | -15.781555118974525 | 4819357 |
| S_z engine, same block, on the fly | 2.33 s | 339 s (set-up 0.7 s, 145 steps 338 s) | 1.5 GB | -15.781555118974525 | 4819357 |
| XDiag 0.6, 36d S_z=0, full space group (144), dim 63,044,766, backend auto, on the fly | 3.70 s | 877 s (set-up 348 s, 143 iterations 529 s) | 38.2 GB | -15.781555118964535 | 4814703 |
| same, backend 3sublattice, on the fly | 7.98 s | 1145 s (set-up 3.9 s, 143 iterations 1141 s) | 4.8 GB | -15.781555118964535 | 4819014 |
| same, backend auto, stored CSR matrix (6.87e9 nonzeros) | 0.979 s | 502 s (set-up 348 s, matrix 14 s, 143 iterations 140 s) | 141.5 GB | -15.781555118964574 | 4819015 |
| same, backend 3sublattice, stored CSR matrix | 0.975 s | 173 s (set-up 3.8 s, matrix 29.9 s, 143 iterations 139.4 s) | 108.1 GB | -15.781555118964574 | 4819192 |
| XDiag 0.6, 36d S_z=0, translations (12), dim 756,273,594, backend auto, on the fly | 18.4 s | 5048 s (set-up 79 s, 270 iterations 4969 s) | 59.0 GB | -15.781555118909354 | 4814703 |

**Same block, same node (the cleanest comparison of implementations).**  On XDiag's own block the S_z engine with its
stored table takes 39 s against XDiag's fastest setting 173 s (4.4x; per step 0.236 vs 0.975 s, 4.1x) in 13.5 vs 108 GB;
on the fly 339 s against 877 s (auto) / 1145 s (sublattice) in 1.5 GB against 38 / 4.8 GB.  At 36d the S_z engine with
the space group is faster than su2ed without it (39 vs 156 s); su2ed's case is the larger systems, where S_z vectors no
longer fit.

Against XDiag's fastest single-node setting (sublattice coding and a stored CSR matrix), su2ed's step is 1.8x faster in
31x less memory, and the ground state takes about the same time (156 vs 173 s).  The step counts differ for a physical
reason: XDiag's sector is the A1 irrep of the full space group, su2ed's is S=0 at Gamma with every point-group irrep, which
holds nearly degenerate low singlets, so its Lanczos needs more steps (energy error after 100 / 143 / 180 steps: 2.8e-3 /
3.4e-5 / 1.3e-6; XDiag after 143 steps: 2.6e-11; job 4819264).  su2ed has no point group yet; restricting it to A1 cuts
both the dimension and the step count.  Against XDiag with the same lattice symmetry (translations, on the fly) su2ed is
32x faster; the translation sector with sublattice coding is in job 4819016.

## 3. CPU node against GPUs (same su2ed plan, seconds per product)

| Case | CPU node (64 cores) | one A100 80 GB | one H100 | 4 H100 (one node) | jobs |
|---|---|---|---|---|---|
| 36d S=0 | 0.547 | 0.641 | 0.290 | 0.092 | 4817132, 4815400, 4812976 (one H100), 4806768 (4 H100) |
| 42b S=0 | 48-52 | 19.46 | 10.08 | 2.74-2.75 | 4816129, 4815400, 4815624, 4806768, 4812021 |

One CPU node equals about one A100 on 36d and is 2.5x slower than one A100 on 42b; it is 1.9x (36d) and 5x (42b) slower
than one H100 (36d 0.2908 s, 42b 10.08 s with K = 16, 32.7 GB; job 4815624) and 6x / 18x slower than a 4-H100 node.  On the GPU, 42b runs at 7.05 TF/s per H100 (job 4806768); on the CPU node at
about 1.5 TF/s (72.0 TFLOP per product).  Memory: 42b needs 72.5 GB of host
memory on the CPU (two vectors and the layouts), 32.6 GB on one A100 with output chunking (K = 16).

## 4. Things found on the way

- The multiplet bases of the parts come from `null_space` / `eigh`; the basis of a degenerate subspace depends on the
  BLAS threading.  The first engine of a process was built before the back end set OpenBLAS to one thread, later
  engines after it, so a vector meant different states in the two engines (product difference 0.82 relative at 36d,
  equal energies).  Fixed by loading the library before the host is built; a saved su2ed vector is only meaningful
  for an engine whose bases were built in the same BLAS state.
- NumPy's OpenBLAS is built with MAX_THREADS = 64; 128 concurrent callers ended in a segmentation fault.  The OpenMP
  thread count is capped at that value (the 128-thread nodes have 64 physical cores, 128 threads gave no gain).
- Not helpful: ordering GEMMs by size (36d 1.29 -> 1.37 s); merging GEMMs (A100 census: < 0.5 % mergeable); row tiles
  that let stage 2 consume each stage-1 row group at once (42b 47.4 -> 49.3 s, 36d S=1 1.64 -> 1.76 s; option
  `rows_bytes`, off); first-touch memory instead of interleaving (36d 0.545 -> 0.66 s, 42b 51.7 -> 60.6 s).
- One node of the cluster ran the bandwidth-bound 42b product 2.4x slower than the others (107-124 s, 36d normal); timing
  jobs exclude it.
- Same-node efficiency of the fused product (busy seconds / threads x wall): 0.97-1.0; 42b is bound by memory traffic
  (stage 2 has about 6 flop per byte; 1.5 TF/s corresponds to about 250 GB/s).

## 5. Plan set-up (shared by the CPU and GPU engines)

The plan builder grows with the number of GEMMs, which grows faster than the dimension with S (36d: 4.1 M GEMMs at S=0,
39.9 M at S=4).  Profile of 36d S=4 (job 4818657, 241 s): `np.unique(axis=0)` on row keys 130 s (structured-dtype sort),
one Python dict per (shape, alpha) group and the split into 9.4 M group arrays ~45 s.  Changes: row keys grouped by
`lexsort` (float alpha by its bit pattern), stage-2 colours stored as packed records (group keys, sizes, pointers in
group order; CPU flat arrays, GPU grouped call built from arrays).  Products are bit-identical to the previous builder
(difference 0.0, jobs 4818744, 4818775); GPU high-spin checks fast = loop = host 2.5e-16 (job 4818776).

| Case | before | after | job |
|---|---|---|---|
| 36d S=0, CPU | 13.3 s | 9.1 s | 4818744 |
| 36d S=1, CPU | 72.3 s | 14.9 s | 4818775 |
| 36d S=4, CPU | 212.8 s | 45.5 s | 4818775 |
| 36d S=0, one A100 (engine set-up) | 19.5-22.6 s | 7.6 s | 4815400, 4818776 |
| 42b S=0, CPU | 29.8 s | 14.3 s | 4818748 |
| 42b S=8 K=1, 4 A100 | 781.5 s | 259.0 s | 4818860, 4818859 |
| 42b S=3 K=0, 4 cards | 830 s (4 H100, 4812035) | 227.8 s (4 A100) | 4818859 |

For the 176 (S, k-star) sectors of a 42b FTLM this is about 39 h -> 11 h of plan set-up.

## 6. Reproduce

```
export PYTHONPATH=src:explore/su2ed OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores
P="numactl --interleave=all python"
$P explore/su2ed/check_kgen.py                       # generated kernels against NumPy
$P explore/su2ed/check_cpu.py                        # CPU engine against the host prototype, 12 and 24 sites
$P explore/su2ed/su2ed_cpu.py 2 2 -2 4 0             # 36d S=0 ground state (one JSON line)
$P explore/su2ed/su2ed_cpu.py 2 2 -2 4 1 - steps:10  # 36d S=1, 10 Lanczos steps
SU2CPU_REPS=1 $P explore/su2ed/su2ed_cpu.py 2 3 -4 1 0 - steps:3   # 42b S=0 (about 75 GB)
$P explore/su2ed/spec_time.py 2 2 -2 4 0             # product without / with specialised kernels
$P explore/su2ed/ab_time.py 2 3 -4 1 0 tile_bytes 0 262144 2       # output tiles off / on
$P explore/su2ed/busy_time.py 2 2 -2 4 0             # parallel efficiency
```
