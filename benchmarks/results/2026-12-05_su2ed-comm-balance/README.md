# su2ed single-node 48-site speedup: communication scheduling + FLOP load balancing (2026-12-05)

Optimizes `explore/su2ed/su2ed_distsym.py` for single-node multi-GPU point-group ED (`48 [[4,0],[0,4]] Gamma S=0 X0`, 4×H100 NV6, FP64, `8x4x4`, `overlap=True`), cutting per-product wall time from **28.73 s** (`553de80`) to **16.86 s** (**1.70×**, `48.9 TF/s` total, `12.2 TF/s` per card) with `max_rel_diff = 1.28e-15` and `pool_used <= 54.32 GB`/card.

## 1. A0 Profiling & FLOP Audit (`553de80`)

On `48 Gamma S=0 X0` (4×H100, all pairs `NV6`, `canAccessPeer = 1`, measured 256 MB `memcpyPeerAsync` = `132.5–132.7 GB/s` per pair), an instrumented product took `29.86 s` (uninstrumented `28.73–28.93 s`):
- **`_sync_side()` host barriers:** `960` calls totaling `18.43 s` (`comm = 18.81 s`, `wait = 10.95 s`, `launch = 0.78 s`, `gemm_gpu = 45.27 card-s`).
- **`seg_add` kernel:** `1,536` launches totaling `add_gpu = [8.084, 7.757, 7.983, 7.685] s`. Each orbit ran in a single 256-thread block with no chunking, leaving large orbits serialized on one SM.
- **P2P copies:** `in_calls = 5,612` (`765.3 GB`, `193.2 GB` self) and `out_calls = 1,536` (`1,727.5 GB`, `431.9 GB` self) serialized onto a single receiving stream per card and including `431.9 GB` of `g == h` self-copies (`pbuf -> recv`).
- **Pack & fold:** `pack_gpu = [1.196, 0.788, 1.039, 0.811] s`, `fold = [3.36, 3.44, 3.40, 3.39] s`.
- **Per-card GEMM & FLOP imbalance:** `gemm_card = [14.28, 8.60, 14.37, 7.86] s` (`max/mean = 1.274`). Assigning part-`c` labels solely by output block size concentrated representative input blocks on small `(t_c, k_c)` labels for `c = 0`:
  - `48 Gamma S=0 X0` (4 cards, `8x4x4`, FP64): `823.923 TF` total, `[260.84, 165.849, 260.04, 137.195] TF`, `max/mean = 1.2663` (`[1.8576, 1.0600, 1.1140]` across layouts `c = 0, 1, 2`), `peak_ov_GB = [52.67, 50.39, 51.74, 50.58]`.
  - `48 M S=1 X2` (8 cards, `8x16x16`, FP32): `6548.441 TF` total, `[756.878, 892.743, 569.297, 861.835, 1116.287, 665.502, 1065.008, 620.891] TF`, `max/mean = 1.3637` (`[2.0076, 1.1097, 1.0641]`), `peak_ov_GB = [67.77..68.71]`.

## 2. A1: Communication Scheduling & `seg_add` (`83c157d`)

1. **Coalesced & task-chunked `seg_add`:** `_fold_orbs` coalesces adjacent `(dst, src)` runs and chunks segments at `ADD_CHUNK = 1 << 15` (`32,768` elements), with `__restrict__` and `#pragma unroll 4` in `seg_add`.
2. **Direct `pbuf` reads for `h == g`:** `recv_seg[g, g]` is set to `(0, 0)`, skipping `431.9 GB` of intra-card `pbuf -> recv` copies and shrinking `recv` arena allocations.
3. **Shift-ordered per-peer P2P streams & persistent thread pool:** `_local_moves` issues copies in conflict-free ring shift order onto per-peer `p2p_streams[g]`, and `_par` reuses a `ThreadPoolExecutor`.
4. **GPU-event-driven `_matvec_overlap_local`:** When `link is None`, eliminates all mid-loop `_sync_side()` barriers and host-thread spawns, enforcing arena aliasing and P2P dependencies via CUDA events with a depth-3 ring throttle.

Result on `48 Gamma S=0 X0` (4×H100, `8x4x4`, FP64): **`28.93 s -> 19.85 s`** (`1.46×`), `max_rel_diff = 3.53e-16`, `l2_rel_diff = 6.60e-17`, `pool_used = [54.56, 51.81, 53.42, 52.22] GB`.

## 3. A2: Joint (FLOP, Output-Size) 2D Load Balancing (`f7daaac`)

1. **Exact representative-block FLOP counter (`_rep_block_flops`):** Computes exact stage-1 + stage-2 FLOPs per representative block for each layout `c in {0, 1, 2}` via `SU2CPU._plan_meta()` and `G.UNIQUE_ROWS` (`~2.8 s` total layout time on 48 sites).
2. **2D LPT greedy + local search (`_balance_2d`, `SU2ED_BALANCE=flop`):** Assigns `own[c]` across cards and `chunk_of[c]` within each card jointly by normalized `(FLOPs, output size)`, then aligns chunk IDs `0..nK-1` per card in descending FLOP order. `home` orbit balancing by `osize` is unchanged.

CPU dry audits after A2:
- `48 Gamma S=0 X0` (4 cards, `8x4x4`, FP64): `[205.990, 205.972, 205.979, 205.982] TF`, **`max/mean = 1.0000`** (`[1.0001, 1.0000, 1.0000]`), `peak_seq_GB = [43.59, 43.53, 43.89, 43.21]`, `peak_ov_GB = [51.42, 51.25, 51.21, 50.53]`.
- `48 M S=1 X2` (8 cards, `8x16x16`, FP32): `[818.303, 818.443, 818.536, 818.164, 818.460, 818.731, 818.630, 819.174] TF`, **`max/mean = 1.0008`** (`[1.0023, 1.0000, 1.0000]`), `peak_seq_GB = [65.48..65.96]`, `peak_ov_GB = [67.72..68.56]`.

## 4. Summary & Full Acceptance Verification

| Case | `553de80` | A1 (`83c157d`) | A1+A2 (`f7daaac`) | Accuracy |
|---|---|---|---|---|
| `48 Gamma S=0 X0` (4×H100, `8x4x4`, FP64) | `28.73 s` | `19.85 s` (`1.46×`) | **`16.86 s` (`1.70×`)** | `max_rel_diff = 1.28e-15` |
| `48` per-card GEMM GPU time | `[14.28, 8.60, 14.37, 7.86] s` | — | **`[11.18, 10.96, 10.91, 11.13] s`** | `l2_rel_diff = 3.57e-16` |
| `48` `pool_used` (GB/card) | `53.17–55.75` | `51.81–54.56` | **`53.44–54.32`** | active `comm_gpu = 4.74 s` |
| `36d Gamma S=0 X0` (2×H100, `1x1x1`) | — | `0.0158 s` (ov=1), `0.0176 s` (ov=0) | `0.0157 s` (ov=1), `0.0172 s` (ov=0) | `9.14e-15` / `9.17e-15` |
| `36d M S=1 X2` (2×H100, `2x2x2`) | — | `0.0963 s` (ov=1), `0.1084 s` (ov=0) | `0.0920 s` (ov=1), `0.1043 s` (ov=0) | `1.17e-14` / `1.17e-14` |
| `42b Gamma S=0 X0` (4×H100, `1x1x1`) | `0.8009 s` | — | **`0.7733 s`** | `E0 = -18.401988921806176` (`9.5e-13` vs ref, 245 steps, `192.9 s`) |
| `42b Gamma S=0 X0` (`2×2` nodes, `link`) | `0.958 s` (ov=1), `1.357 s` (ov=0) | — | `0.9654 s` (ov=1), `1.4252 s` (ov=0) | — |

## 5. Review: same-allocation checks and an ordering fix (`bf2a30c`)

Event ordering.  In `_matvec_overlap_local` the order between steps was carried only by the copies of each step.  In
the arena, `pack` starts where `pbuf` starts and `xst` overlaps `pbuf` and `recv`.  Two orderings were therefore
missing: a fold could rewrite `pbuf` while the previous adds (which now read the card's own share from `pbuf`) or
copies out of it were still running, when the card had no outgoing copy in the next step or at the last step; and a
copy into `xst` of card h waited for h's adds but not for the copies out of h's `pbuf` to the other cards.  Neither
showed up in the tests above (the GEMMs between them are long), but both depend on timing.  `bf2a30c` adds two events
per card: every fold waits for the last side-stream work of its card, and every copy into `xst` waits until the card's
partial sums are added and copied out.  When the copies are present these waits are already satisfied.

Same allocation, one node of four H100 (product medians of three; outputs against the first version):

| Case | main `c2de286` | branch `eb6a96b` | with fix `bf2a30c` |
|---|---|---|---|
| 42b Gamma S=0, 1x1x1 | 0.7851 s | 0.7563 s (2.3e-16) | 0.7564 s (7.4e-16) |
| 48 Gamma S=0, 8x4x4 | 28.73 s (another node) | 16.89 s | 16.89 s (5.3e-16 *) |

\* 48 sites: the first 5e7 entries of every card against the branch; three dot products of the whole output agree to
2.6e-15.  A second main instance in the same job differs from the first by 7.4e-16.  36d checks against one card with the fix:
Gamma 1x1x1 on 2 and 4 cards 9.1e-15 / 9.2e-15 (overlap on and off), M S=1 2x2x2 1.2e-14, and with many chunks
(4x4x4 on 3 and 4 cards, 8x4x4, 16x2x2) 9.2e-15 to 1.2e-14.

Two nodes of two H100 (42b Gamma S=0, link), same allocation, alternating runs:

| | main `c2de286` | branch, FLOP balance (default) | branch, `SU2ED_BALANCE=size` |
|---|---|---|---|
| overlap on | 0.9508 / 0.9590 s | 0.9350 / 0.9296 s | 0.9507 / 0.9551 s |
| overlap off | 1.3784 / 1.3656 s | 1.3458 / 1.3325 s | 1.3650 / 1.3649 s |
| against one card | 5.19e-14 | 5.19e-14 | |

The two-node rows of section 4 (0.958 / 1.357 s) come from an earlier job on other nodes; on the same nodes the
branch is 2-3 % faster than main.  The two-node path is unchanged by `bf2a30c`.

The 42b energy -18.401988921806176 (245 steps) stops 5.6e-12 above the converged value -18.401988921811768
(FP64 Lanczos continued to 450 steps, and a residual of 2.3e-11 in
[2026-12-05_su2ed-mixed-refine](../2026-12-05_su2ed-mixed-refine/README.md)); the earlier reference
-18.40198892180523 is 6.5e-12 high for the same reason.

Same-node A/B of several versions of `su2ed_distsym.py` in one process:
`python explore/su2ed/tflops/ab_distsym_versions.py out.json 4 0 0 4 0 G X0 4 8x4x4 old=<dir> new=<dir>`
(each `<dir>` a checkout of the repository).
