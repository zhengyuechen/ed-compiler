Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# YC8 two-layer excitation product: one-card segment timing (for choosing the two-card split, 2026-11-26)

Origin of the task: the author, about 22:00 NY: "for YC8, first do one-card segment timing and a communication measurement at two-node production size, and choose the split yourself based on the results". The split is decided by the engine line (EDC performance session); this file only provides data and analysis.

- Code: ed-compiler branch `two-card`, `daff2c0`, `e965720`; the script is `explore/kagome_inf/seg_apply.py`.
- Engine: the `code_fine` used by 4718052, with only this one script added.
- Job: 4719611, 1 H100, <node>.

## How it was measured

The merged-layer (two-layer) excitation is constructed the region_test way with `hostbg=1 slab=4`, σ=(1,0), p=0. First 1 warm-up product, then 5 timed ones.

Every wrapped call synchronises the device at start and end, and nested calls are subtracted from their parent, so the segments add up to the whole product. The segments are:
- `HX[l].apply`: the slab product of B on its own layer;
- `steps.local`: the environment terms of the layer itself;
- the steps on the B environment chain outside GMRES: `left_step_B[l]`, `right_step_B[l]`, `open_left[l]`;
- three GMRES runs: the transfer steps of each are timed per layer, the rest (Gram-Schmidt plus small host problems) listed separately;
- `project`, layout conversion and other overhead.

## D=1560 (the 4718052 state)

- 7.942 s per product, the 5 runs differ by less than 0.03 s; about 8.13 s inside the production solve, the extra being Lanczos's own overhead.
- Peak usage on the card during the product 61.1 GiB; 54.3 GiB after construction.

| Category | Time | Share |
|---|---|---|
| B steps on the environment chain outside GMRES | 4.857 s | 61.2% |
| Layer's own environment terms `steps.local` | 1.155 s | 14.5% |
| GMRES transfer steps | 1.028 s | 12.9% |
| B on its own layer `HX[l].apply` | 0.753 s | 9.5% |
| project | 0.089 s | 1.1% |
| Other (layout, Gram-Schmidt, small host problems etc.) | 0.061 s | 0.8% |

Breakdown:

| Segment | Time | Calls |
|---|---|---|
| right_step_B[1] | 1.456 s | 4 |
| right_step_B[0] | 1.143 s | 3 |
| left_step_B[0] | 0.941 s | 2 |
| left_step_B[1] | 0.302 s | 1 |
| open_left[1] | 0.613 s | 2 |
| open_left[0] | 0.403 s | 2 |
| local[0] | 0.617 s | 1 |
| local[1] | 0.538 s | 1 |
| HX[0].apply | 0.375 s | 1 |
| HX[1].apply | 0.379 s | 1 |
| gmres right transfer, layer 0 / 1 | 0.362 / 0.364 s | 16 per layer |
| gmres left transfer, layer 0 / 1 | 0.152 / 0.150 s | 7 per layer |

GMRES takes 7–8 iterations each time. In all three GMRES runs, each iteration passes a block of 122,562 numbers (0.94 MiB).

Totals per layer: layer 0 3.99 s, layer 1 3.80 s; the two layers are essentially balanced.

Totals per chain:
- left chain (left_step_B, open_left, left GMRES) 2.56 s;
- right chain (right_step_B, right GMRES) 3.33 s;
- layer's own terms (local plus HX): layer 0 0.99 s, layer 1 0.92 s.

## D=800 (smaller control)

- 2.173 s per product, peak usage on the card 19.8 GiB.
- Shares: B steps 57.0%, GMRES transfer 17.2%, local 14.2%, HX 9.2%, project 1.2%.
- Per layer: 1.09 s vs 1.04 s. Left chain 0.68 s, right chain 0.93 s.
- GMRES 7 iterations each time, 0.25 MiB per block.

## Sizes (recorded by 4719544, D=1560)

| Quantity | Size |
|---|---|
| Vector | 770,221,520 numbers, 6.16 GB; half per layer, 3.08 GB |
| LB, R1 environment blocks | about 12.3 × ten thousand numbers per layer, about 1 MB |
| LX, RY environment blocks | 138–205 × ten thousand numbers per layer, 11–16 MB |
| Usage after construction | 54.3 GiB |

## What this means for the two splits (for the engine line to choose)

**A: split by layer, one layer per card.**
- The two layers' workloads are balanced: 3.99 s vs 3.80 s.
- Only environment blocks pass between the cards (about 1–16 MB), about 30 times per product; Lanczos's two dot products become scalar sums.
- No vector exchange needed; each card stores only its own layer's vector and data, roughly halving GPU memory.
- The left and right environment chains run in opposite directions: the left chain goes 0→1, the right chain 1→0. The two cards can take turns advancing one chain each, while the layers' own terms run fully in parallel.
- Rough estimate per product ≈ the longer right chain 3.33 s + layer's own terms about 0.99 s + project about 0.05 s ≈ 4.4 s, plus block-transfer latency, about 1.7–1.8 times. This is an estimate, not measured.

**B: split by label segment.**
- Every step can be halved, ideally 7.94 s → about 3.97 s.
- But every product must exchange the result vector: 3.08 GB in both directions, or 6.16 GB one way; the rate depends on the measurement in 4719108.
- The input vector must exist on both cards, so this part of GPU memory does not shrink.

## Reproduction

```bash
cd ${EDC_ROOT}/seg_apply_20261126 && sbatch seg.sbatch   # 4719611
```

Raw data in `seg_4719611/`: two JSON files (segments of each product, GMRES records, sizes), log, smi, sbatch, `inputs.sha256`.

## Addendum: GPU memory census and target bond dimension under split A

The split has been fixed as A. The reason is that TCP between two nodes actually only runs over 1 Gb/s Ethernet (about 0.12 GB/s, 4719108), so split B would spend an extra 26–52 s per product transferring vectors.

**D=1560 resident after construction 29.5 GiB:**
- Shared part 16.8 GiB: work blocks 12.47 GiB (4 blocks, each the size of one layer's product) and slab blocks 4.28 GiB (bounded by the slab_gb limit).
- Per layer 6.36 GiB (`UAL`, `ARs` 3.12 GiB each).
- Apart from the slab blocks, every part grows as $D^2$. At D=800, shared 7.48 GiB, per layer 1.78 GiB.

**Peaks:**
- 54.3 GiB during construction, 61.1 GiB during the product. The part above resident during the product: x, y together 11.5 GiB, vector-sized temporaries 20.2 GiB.
- Whole solve 66.8 GiB.

**Per-card estimate under split A:** work blocks and slab blocks, one copy per card each, are not halved; the layer's own data, vectors and temporaries are halved. At D=1560 about 44.7 GiB per card, versus 66.8 GiB on one card.

| D | One card | Split A per card |
|---|---|---|
| 1700 | 78.6 GiB (at the limit) | 52.2 GiB |
| 1900 | 97.1 GiB | 64.2 GiB |
| 2000 | 107.1 GiB | 70.7 GiB |

So one card goes up to at most D≈1690; for answering "a bond dimension that does not fit on one card" D≈1900 can be used.

**Obstacle: there is no D=1900 background state.** The largest existing YC8 state is 1560, and one-card VUMPS already has a pool peak of 77.6 GB at 1560, so it cannot grow to 1900. Options:
- use only a state enlarged by spectral growth and not converged, answering only whether the computation can finish;
- first measure VUMPS's actual usage (in-use);
- two-card VUMPS.

This item awaits a decision by the engine line or the author. The full plan is in the session-shared note `yc8-two-card-split-A-plan.md`.

## Split A phase one: two-rank check on one card (2026-11-26)

Code: ed-compiler branch `two-card`, `770b753`, `f12f634`, not merged into main.

Changes:
- `ExcitationGPU` and `UniformGPU` accept `own=`, `link=`: the card holds only the data of its own rank's layer.
- The background environment fixed points, the B environment chain and the GMRES inside it are all computed per layer by the owning rank.
- Only environment blocks pass between the cards, 21 + 2×(number of GMRES applications) messages per product, no vectors.
- Lanczos uses globally reduced dot products; the starting vector is a slice of the one-card vector.
- Communication goes through a small interface (`send`/`recv`/`allreduce`/`barrier`); hooking up `edc_link` needs only one adapter class.

| Job | Case | Result |
|---|---|---|
| 4720103 | D=120, slab=4 | all 74 pass |
| 4720195 | D=120, slab=0.02, blocked by label segment (production path) | all 68 pass |

Common conclusions of the two checks:
- When a single process owns both layers, the construction arrays, product output, levels and true residuals are bit-identical to main `8f91b8b`.
- Two ranks simulated with two threads on one card, both sequential and interleaved scheduling checked:
  - product output bit-identical;
  - levels relative difference 1.2e-14, not bit-identical, because the distributed dot product adds two partial sums;
  - true residuals 4.537e-07 / 1.063e-06, one card 4.535e-07 / 1.062e-06;
  - 57 messages per product, as designed, with no message larger than an environment block;
  - resident GPU memory per rank lower than on one card.

The D=800 thread simulation needs two full baseline solves plus full solves under both schedules, more than 1 hour, and was cut off at the time limit. Before the cutoff the single-process part had passed bit-for-bit, with no deadlock. D=800 and D=1560 are instead compared by the real two-process runs of phase two.

## Split A phase two: real two processes (2026-11-27)

Code: ed-compiler branch `two-card` (`10e07ac`, `a320085`, `7ec1b39`, `744fc3e`), not merged into main. Transport uses `edc_link`: CUDA IPC within one node, NCCL across nodes.

Two problems were found along the way:
- **allreduce type mismatch:** in a broadcast one side sent a float and the other an integer 0, and `edc_link` refused it. Changed to fixed-format float64 records (`a320085`).
- **Stream race (located by 4720868):** on a non-blocking stream, `edc_link` on receive takes a block from the caller's memory pool but writes to it on the default stream, possibly overwriting data still queued for computation. As a result, two products of the same vector differed relatively by 5e-4. Changed so that every process runs on the default stream and completes the computation on its stream before each message receive (`7ec1b39`). After the fix, repeated products of the same vector are bit-identical, and bit-identical to one card.

### Question one: how much faster at the same bond dimension D=1560

Conditions: the converged state of 4718052, Lanczos parameters exactly the same as 4718986 (`nev=2 maxit=900 level_tol=1e-12 residuals=true`, one replay), interleaved scheduling. The main metric is the solve wall clock until both levels have true residuals.

| Run | Solve wall clock | Of which Lanczos / replay and check | Products | True residuals | Peak usage per card |
|---|---|---|---|---|---|
| One card 4718986 | **5,559.6 s** | 2,529.5 / 3,030.2 s (8.13 s per product) | 311 + 312 | 4.87e-08, 2.25e-06 | 66.8 GiB |
| One node two cards 4720909 (IPC) | **4,241.7 s (1.31×)** | 2,102 / 2,139 s (6.76 s per product) | 311 + 312 | 5.07e-08, 2.35e-06 | 43.2 GiB |
| Two nodes two cards 4720910 (NCCL) | **4,273.8 s (1.30×)** | 2,103 / 2,171 s | 311 + 312 | 5.07e-08, 2.35e-06 | 43.2 GiB |

- The levels of the two two-card runs are bit-identical; they differ from one card by less than 9e-14 (relative).
- True residuals differ from one card by about 4%: the distributed dot products sum in a different order, so the Lanczos trajectory differs slightly.
- D=800 was verified the same way: one card 1,277.7 s → two cards 1,003.0 s (1.27×), levels differ by about 2e-14, true residuals 2.659e-09 / 1.493e-06, consistent with one card.
- The speed-up is only 1.3 times, below the 1.7–1.8 times estimated for full overlap: the left and right environment chains and the three GMRES runs are essentially done in turns between the two cards, without real overlap. Communication itself costs only a few milliseconds per product, and across nodes is almost as fast as within a node. The next step is two-card segment timing to find the serial parts.

### Question two: can a bond dimension that does not fit on one card now be completed

**The following uses an unconverged background state, only for the two-card feasibility test; it is not a physics result. The levels do not go into the physics gap table and are not listed here.**

- Background: the D=1560 state enlarged by the spectral rule to D≈1900, then 5 VUMPS iterations (error 1e-4).
- Bond dimensions actually entering the contraction: single-layer bonds [1936, 1925, 1986, 1940]; the two bonds of the merged layer are 1936 and 1986.
- Vector length: 1,171,839,780 numbers (9.37 GB), half per card.

| Run | Result |
|---|---|
| One card (4720911 step one) | **Does not fit**: out of GPU memory while constructing the excitation (the `E_ref` step), 79.7 GB allocated, failed request 5.07 GB |
| One node two cards (4720911 step two) | **Completed** |

Details of the two-card step:
- Solve 6,380.8 s: Lanczos 2,970 s (291 products, 10.2 s each), replay and check 3,410 s (292 products).
- True residuals of the two levels: 1.48e-07, 1.93e-06.
- Peak usage per card 65.4 GiB (pool 70.3 GiB; nvidia-smi 78.3 / 73.3 GB).
- Preparation time: host merge 366–756 s, construction 230–738 s; whole-step wall clock 2:05:35.

Raw data:
- JSON and logs for D=800 and D=1560 in `split_a_phase2/`.
- The JSON of the capacity test contains levels and stays only on the cluster in `edc/two_card_feasibility_20261126/out/`, not copied here.

## Two-card segment timeline: why only 1.3 times faster (2026-11-27)

Jobs: 4731680 (one node, IPC), 4731681 (two nodes, NCCL). Conditions: D=1560, interleaved scheduling, 1 warm-up plus 5 timed products.

Timing method:
- The device is synchronised before and after each compute fragment; each link call (send / recv / reduce / barrier) is recorded as waiting.
- The two processes use a common clock: the clock offset of rank 1 is estimated from the shortest of 30 round trips; one node offset 6 µs, two nodes round trip 0.4 ms.
- Code: `seg_dist.py`, `seg_dist_analyze.py` on branch `two-card` (`98583eb`).

### Time per product (average of 5)

| | One node | Two nodes | One card |
|---|---|---|---|
| Wall clock per product | 6.663 s | 6.654 s | 7.942 s |
| Both cards computing | 1.32 s (19.9%) | 1.32 s (19.8%) | — |
| Only card 0 computing | 2.75 s | 2.75 s | — |
| Only card 1 computing | 2.56 s | 2.54 s | — |
| Card 0: compute / wait | 4.07 / 2.57 s | 4.07 / 2.56 s | — |
| Card 1: compute / wait | 3.88 / 2.68 s | — | — |

Each card spends about 39–41% of its time waiting for the other. The waiting is almost all in recv, and the transfer itself is only milliseconds, so two nodes behave the same as one node.

### Serial parts (one card computes while the other waits, per product)

| Step | Card | Time | Of which serial |
|---|---|---|---|
| left.affine[0] (two calls) | card 0 | 1.35 s | 1.33 s |
| right.affine[1] (two calls) | card 1 | 1.41 s | 1.41 s |
| right.affine[0] | card 0 | 0.63 s | 0.63 s |
| left.affine[1] | card 1 | 0.61 s | 0.59 s |
| right.open[0] | card 0 | 0.50 s | 0.50 s |
| left.open[1] | card 1 | 0.31 s | 0.31 s |
| transfer steps of the second right-side GMRES | alternating between the two cards | about 0.36 s per card | 0.21 s per card |

Only three places are truly parallel:
- the layer's own terms `HX[l]` and `local[l]`, about 1.0 s;
- the transfer steps of the left GMRES and the first right-side GMRES, the two alternating;
- the project at the start and end.

### Timeline (product 1)

`timeline_node_D1560_product1.svg`, in time order:

| Time | Card 0 | Card 1 |
|---|---|---|
| 0–0.34 s | waiting | left.open[1] |
| 0.34–1.02 s | left.affine[0] | waiting |
| 1.02–1.63 s | waiting | left.affine[1] |
| 1.63–1.99 s | two GMRES alternating | two GMRES alternating |
| 1.99–2.67 s | left.affine[0] (second time) | waiting |
| 2.72–3.21 s | right.open[0] | waiting |
| 3.21–3.92 s | waiting | right.affine[1] |
| 3.92–4.55 s | right.affine[0] | waiting |
| 4.55–4.92 s | third GMRES ping-pong | third GMRES ping-pong |
| 4.92–5.63 s | waiting | right.affine[1] (second time) |
| 5.63–6.63 s | HX[0] + local[0] | HX[1] + local[1] |

Conclusion: the environment phase (0–5.6 s) is essentially done in turns. Interleaved scheduling pairs the heavy steps of the left chain with the light steps of the right chain (overlap, 0.03 s); once the left chain is done, the heavy steps of the right chain can only run alone.

### What to change so that both chains and GMRES run on the two cards at the same time (estimate, not implemented)

**1. Split each heavy step into two parts.** From the code, each step is linear in the environment block passed in along the chain:
- Left step: $\mathrm{out}=P(T\,L_B)+P(S\,L_X)+P(\mathrm{src}(B))$. Here $L_X$ comes from `open_left` and depends only on the layer's own B.
- The right step is similar.
- The part depending only on the layer's own B (the source term) takes almost all of the step's time: 0.6–0.7 s. The transfer part that really depends on the chain input is only about 0.02 s, comparable to a GMRES transfer step.

So at the very start of the product, each card can compute all source terms of both chains for its own layer at once, with the two cards in parallel. After that the chains themselves are left with only the cheap transfers.

**2. Remove repeated computation.** Currently left.affine[0] and right.affine[1] are each called twice, and the second call recomputes the same B source term (about 0.65–0.7 s each). The R1-dependent `hr(U_{A_L}R_1^T)` part of the right chain can be computed in parallel for both layers once R1 is available on both bonds.

**Rough estimate:**
- Parallel work per card about 2.6–2.8 s: source terms, open, HX, local, the R1 part.
- Serial chain transfers plus three GMRES about 0.8–1.0 s, where the left GMRES and the first right-side GMRES can run at the same time.
- About 3.6–3.8 s per product: about 1.8 times faster than the current 6.66 s, and about 2.1 times faster than one card at 7.94 s.
- Item 2 applies to one card as well: one card is also recomputing the B source terms (left_step_B[0] 2 times, right_step_B[1] 4 times, right_step_B[0] 3 times); after deduplication one card itself will get faster, so the comparison should be against the new one-card time.

These are all estimates, not implemented.
