Excerpt of research/(internal) the section "Benchmark line (engine performance acceptance)"; original lines 83-100 (copied 2026-11-30; the original is not maintained here)

<!-- original lines 83-100 -->
### Benchmark line (engine performance acceptance)

- **09:07 YC8 two-layer excitation on two cards (split A, one layer per card) acceptance: answers to the two questions.** The code is on ed-compiler branch `two-card`, not merged into main.
  - **Same bond dimension D=1560 (converged state, parameters as in 4718986):** both levels run until the true residual is reached:
    - one card 5,559.6 s;
    - two cards on one node 4,241.7 s (1.31×);
    - two cards on two nodes (NCCL) 4,273.8 s (1.30×).

    The levels differ from one card by less than 9e-14, true residuals 5.07e-08 / 2.35e-06 (one card 4.87e-08 / 2.25e-06), the number of products is the same, peak per card 43.2 GiB (one card 66.8 GiB). The speedup is below the expected 1.7–1.8 times because the two environment chains and GMRES essentially take turns on the two cards; communication is only a few ms per product.
  - **A bond dimension that does not fit on one card (D≈1900, unconverged background state, only a two-card feasibility test, not a physics result):**
    - actual bond dimension 1936 / 1986;
    - one card runs out of GPU memory during construction;
    - two cards on one node complete, solve 6,381 s, true residuals 1.48e-07 / 1.93e-06, peak per card 65.4 GiB.
  - **Mid-run fixes:** two problems were fixed: mismatched types at the two ends of the allreduce, and a race under non-blocking streams (repeated products of the same vector differed by 5e-4; after the fix the result is bit-identical to one card).
  - Detailed table in `results/2026-11-26_yc8-two-card-seg/README.md`.
- **10:23 Distance-three probe D=500 (total weight of this stored state).** Ring reduction: $\langle(C^z)^2\rangle=10.667266581773$ (imaginary part $1.4\times10^{-17}$), $Q_{500}=0.013889670028$; D=200 gives 0.014223240800 (−2.3%). Stored state `t48_S0K0_s_D500.pkl` (E $-20.93983658$, 0.118 above exact). 4720678: 17240 s, memory pool reserved 20.7 GiB (H100). D=1000 is running (4720955, past halfway).
- **11:53 Distance-three probe D=1000 (REPORT.md §10.z).** $Q_{1000}=0.013756440321$ ($\langle(C^z)^2\rangle=10.564946166624$), 0.96% below D=500 (200→500 was 2.35% lower). 21439 s, memory pool 76.2 GiB; D=1500 does not fit in GPU memory.
