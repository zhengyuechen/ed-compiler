# su2ed GEMM kernels on H100: 6.8 -> 12.6 TF/s per product (2026-12-05)

su2ed (SU(2) x momentum x point-group exact diagonalisation of the kagome Heisenberg model) spends about 90 % of a
product in two stages of small dense double-precision GEMMs (stage 1: the first factor of every pair term into the
intermediate T; stage 2: the second factor, merged over K windows).  Before this round both stages ran through the
cuBLAS grouped GEMM, which on H100 dispatched an SM80 kernel (`d884gemm_grouped_64x64`) and reached 6.8 TF/s on the 42b
singlet.  This round replaces them with our own SM90 kernels and selects the tile shape per GEMM shape by measurement.
Code: `explore/su2ed/su2ed_kernels.py`, `su2ed_gpu.py`, `grouped_gemm.py` (main `c2de286`); benchmark scripts in
`explore/su2ed/tflops/`.

Clusters: 36d = (2,2),(-2,4); 42b = (2,3),(-4,1); 48 = (4,0),(0,4).  Hardware: H100 80GB HBM3 (SXM), four per node;
CPU nodes 2 x 32 cores.  TF/s = useful flops of the plan (counted from the GEMM list, `profile_su2ed_h100.py`) divided
by the measured product time; 42b Gamma S=0 is 33,978 Gflop per product.

## 1. What changed

| Step | Change | Switch (default) |
|---|---|---|
| Opt 1 | Batched kernel for GEMMs with m, k <= 32 | `SU2ED_SMALL_GEMM=1` (opt-in) |
| V2 | Stage 2 with K windows merged (one output tile accumulates every window of the same output), SM90 FP64 `mma.sync.m16n8k16`, BM in {32, 48, 64, 80} x 64 x 16 tiles, XOR-swizzled shared memory, `cp.async` double buffering; the same for stage 1; Level-B merge of connected components of the window graph within the preallocated T | `SU2ED_KMERGE_MMA=1`, `SU2ED_S1_MMA=1`, `SU2ED_CC_KMERGE=1` (on) |
| V3 | BN = 128 tiles with 3- and 4-stage `cp.async` pipelines in dynamic shared memory, coalesced output through shared memory; tile chosen per (m class, n class) by timing each candidate once and caching the choice on disk | `SU2ED_TILE_AUTOTUNE=1` (on) |
| Memory | `SU2ED_MEM_MODE=low`: T cut into slices of `SU2ED_TCAP_MB` (256 MB), plans staged from pinned host memory with asynchronous copies | `fast` (default) |

All 15 kernels compile with zero register spill (`nvcc -arch=sm_90 -Xptxas -v`).  The SM90 path is used only when the
device has compute capability 9.0 (H100, H200); other GPUs keep the cuBLAS path.

## 2. One H100, same node, same inputs

Baseline = the same code with `SU2ED_KMERGE_MMA=0 SU2ED_S1_MMA=0 SU2ED_CC_KMERGE=0`.  Median of three products;
the outputs agree with the baseline output to 9.7e-16 (relative, max norm) or better.

| Case | Baseline | V2 | V3 (auto tiles) | V3 vs V2 | V3 vs baseline |
|---|---|---|---|---|---|
| 36d Gamma S=0 X0 (1x1x1) | 0.03473 s (0.95 TF/s) | 0.01896 s (1.74) | 0.01891 s (1.745) | 1.00x | 1.84x |
| 36d M S=1 X2 (2x2x2) | 0.24317 s (0.41) | 0.11311 s (0.88) | 0.11288 s (0.886) | 1.00x | 2.15x |
| 42b Gamma S=0 X0 (1x1x1) | 5.01526 s (6.775) | 3.32437 s (10.221) | 2.68644 s (12.648) | 1.24x | 1.87x |
| 42b Gamma S=1 X0 (4x2x2) | 14.436 s (6.436)* | 9.99553 s (9.295) | 8.29686 s (11.198) | 1.20x | 1.74x |

\* separate profiling run on another H100.

A first V3 with a fixed BN = 128 table was 13-14 % slower than V2 on 36d (small shapes waste most of a wide tile);
per-shape selection removed this.

Stage breakdown, 42b Gamma S=0 (Nsight Systems, one product):

| | V2 | V3 |
|---|---|---|
| total | 3.333 s (10.19 TF/s) | 2.710 s (12.54 TF/s) |
| stage 1 | 1.142 s (9.08 TF/s) | 0.842 s (12.31 TF/s) |
| stage 2 | 1.897 s (12.45 TF/s) | 1.559 s (15.15 TF/s) |
| expansion, fold, q = 0 diagonal, adds | 0.294 s | 0.309 s |

Bounds for comparison: H100 FP64 tensor-core peak 67 TF/s; the plan's two-stage roofline (each stage reading its
operands from memory) 17.1 TF/s, with K windows merged 34.6 TF/s.  V3 is at 37 % of the merged bound.

Single-shape timing of the stage-2 kernel (hot 42b shape m x n x k = 74 x 5180 x 73, 20 windows): V2 tile 80x64
13.49 TF/s, V3 48x128 four-stage 19.38 TF/s (+44 %).  The same kernel family on the 44 x 5180 x 44 shape went from
7.84 to 18.89 TF/s, but against the 80-row tile, which V2's selection (fewest padded rows) would not have used for
m = 44; the end-to-end gain is the table above.  Further stage-1 variants (four stages, 16-byte loads, other warp
layouts) did not beat the chosen three-stage kernel (12.9 TF/s on 42b).

Accuracy: 42b Gamma S=0 Lanczos (tolerance 1e-12 on the energy) E0 = -18.40198892180523 in 635.6 s (V2 779.8 s);
reference -18.401988921804215.  FP32 option (`SU2ED_FP32=1`, products and storage in FP32, Lanczos reductions in
FP64): 36d product relative difference 1.5e-7, E0 = -15.781551287654 (FP64 -15.781555118990687).  Small clusters 12,
18b and 24 against the host prototype: 1.0e-15 in both memory modes; the CPU back end check: 2.0e-15.

## 3. Memory modes

| Case | Mode | Product | Memory pool | T |
|---|---|---|---|---|
| 42b Gamma S=0, overlap on | fast | 2.694 s | 43.71 GB | 7.42 GB |
| | low (256 MB) | 4.818 s | 36.01 GB | 0.27 GB |
| 42b Gamma S=0, overlap off | fast | 2.687 s | 29.44 GB | 7.42 GB |
| | low (256 MB) | 4.784 s | 28.61 GB | 0.27 GB |
| 42b Gamma S=1 (4x2x2) | fast | 8.297 s | 51.74 GB | |
| | low (256 MB) | 10.641 s | 50.10 GB | |

`low` is 1.3-1.8x slower and saves 3-18 % of the memory: it shrinks T and the plans, not the two Lanczos vectors that
dominate large sectors.  It stays opt-in.  Finer chunks and turning the overlap off save more at smaller cost (section 5).

## 4. Two nodes, two H100 each (42b Gamma S=0)

| | V2 | V3 |
|---|---|---|
| product, overlap on | 1.100 s | 0.958 s |
| product, overlap off | 1.537 s | 1.357 s |
| efficiency against one card (overlap on) | 76 % | 70 % |

V3 per process: GEMM 0.42-0.47 s, exchanges 0.16-0.27 s, about 15 GB per card per product across the nodes (the
nodes have no GPUDirect RDMA; transfers go through host memory).  Faster products expose more of the exchange.

## 5. 48 sites: work and memory per card (dry plans on CPU nodes)

Per-card counts from the actual plans (`audit_48_allcards.py`, `run_b48_split.py`).  Memory = fullest card, two
Lanczos vectors plus buffers, sequential / overlapped product.

| Sector | Cards, chunks | Precision | Two vectors | Peak per card |
|---|---|---|---|---|
| Gamma S=0 X0 | 4, 8x2x2 | FP64 | 31.89 GB | 52.38 / 71.07 GB |
| | 4, 8x4x4 | FP64 | 31.89 GB | 42.90 / 52.67 GB |
| | 8, 8x2x2 | FP64 | 15.94 GB | 31.05 / 45.36 GB |
| M S=1 X2 | 8, 8x4x4 | FP64 | 122.66 GB | 148.11 / 169.40 GB |
| | 8, 8x16x16 | FP64 | 122.66 GB | 130.80 / 137.31 GB |
| | 8, 8x4x4 | FP32 | 61.33 GB | 74.10 / 84.75 GB |
| | 8, 8x16x16 | FP32 | 61.33 GB | 65.45 / 68.71 GB |

- The Gamma singlet fits one node of four H100 in FP64.  The M triplet needs FP32 on eight H100, or more memory per
  card (H200, 141 GB), or vectors held partly in host memory.
- Flops per product: Gamma S=0 0.824 Pflop, M S=1 6.548 Pflop (8 cards).  The vector pieces are equal, but the work
  is not: per card 60-152 Tflop at Gamma (max/mean 1.48) and max/mean 1.36 at M (42b: 1.02).  The slowest card sets
  the product time, so assigning work by flops is worth up to these factors.
- Flops per byte crossing between two nodes (8 cards as 2 x 4): 42b 1171 Gflop/GB, 48 Gamma 1022, 48 M 2017.
- An earlier census of the less symmetric 48-site torus (2,4),(-2,4) gave 2.88 Pflop at Gamma; the numbers above are
  for the torus (4,0),(0,4) with the full point group (order 12 at Gamma, 4 at M).

## 6. Reproduce

From the repository root, `PYTHONPATH=src:explore/su2ed`:

```sh
python explore/su2ed/tflops/ab_test.py check                                   # small clusters vs prototype
python explore/su2ed/tflops/ab_test.py bench 2 3 -4 1 0 G X0 1x1x1 33978 ref.json  # 42b product; first call writes ref.json
SU2ED_KMERGE_MMA=0 SU2ED_S1_MMA=0 SU2ED_CC_KMERGE=0 python explore/su2ed/tflops/ab_test.py bench 2 3 -4 1 0 G X0 1x1x1 33978 ref.json
python explore/su2ed/su2ed_distsym.py 2 3 -4 1 0 G X0 1 1x1x1                 # product + Lanczos, one card
python explore/su2ed/tflops/profile_su2ed_h100.py 2 3 -4 1 0 G X0 distsym 1x1x1  # stage times and flop census
python explore/su2ed/tflops/test_v3_sm90.py                                     # single-shape kernel timing
python explore/su2ed/tflops/run_b48_split.py 0 G X0                             # 48 budgets (CPU only)
python explore/su2ed/tflops/run_48gs.py out.json 4 8x4x4                        # 48 Gamma S=0 ground state, 4 cards
```

`Su2edScheduleSoundness.lean` (core Lean 4, no Mathlib) proves, over the integers, the identities the kernels rely on:
the transpose form of stage 1, absorption of the scale factor into an operand, the first write with beta = 0, the
merged-window sum, and disjoint T intervals for batched steps.  It does not model floating-point rounding; the
numerical checks above cover that.
