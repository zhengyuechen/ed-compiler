# su2ed ground states from FP32 products plus three FP64 products (2026-12-05)

Question: can the products of a ground-state run be done in FP32 (half the vector memory) and still give the FP64
energy?  Method (`explore/su2ed/tflops/refine_fp32_fp64.py`):

1. FP32 two-vector Lanczos (`SU2DistSym(fp32=True)`, the arithmetic of `lanczos2`) until the lowest Ritz value changes
   by less than 1e-6; a second pass regenerates the Lanczos vectors from the stored coefficients and adds up the Ritz
   vector x in FP64.
2. Correction steps.  One FP64 product gives w = Hx, theta = x.w and the residual r = w - theta x.  Unless
   |r| <= 1e-9, solve the projected correction equation (I - xx^T)(H - theta)(I - xx^T) t = -r with t orthogonal to x
   by conjugate gradients whose products are FP32 (vectors and scalars FP64 in this test), to relative residual 1e-4,
   and set x <- (x + t)/|x + t|.

The energy is the Rayleigh quotient theta of the last FP64 product.  Its error is at most |r|^2 / (lambda_1 - theta),
with lambda_1 the next eigenvalue of the sector (estimated from the FP32 run: gaps 0.0138 at 36d Gamma, 0.028 at
36d M, 0.030 at 42b), i.e. below 1e-19 here.

## Results (H100)

| Sector | Cards | FP32 products (Lanczos, Ritz vector, CG) | FP64 products | Residual per FP64 product | Energy |
|---|---|---|---|---|---|
| 36d Gamma S=0 X0 | 1 | 348 (85, 84, 179) | 3 | 2.4e-3, 1.9e-7, 1.4e-11 | -15.781555118990717 |
| 36d M S=1 X2 (2x2x2) | 1 | 568 (122, 121, 325) | 3 | 2.6e-3, 3.9e-7, 3.9e-11 | -15.617365217336571 |
| 42b Gamma S=0 X0 | 4 | 605 (153, 152, 300) | 3 | 2.6e-3, 2.5e-7, 2.3e-11 | -18.401988921811768 |

FP64 products are 0.5-0.9 % of all products.  Variants on 36d Gamma: FP32 Lanczos to 1e-8 instead of 1e-6:
-15.78155511899072 (387 + 3 products); CG to 1e-3 instead of 1e-4: -15.781555118990712 (392 + 4 products).

Comparison with FP64 Lanczos in the same jobs:

| Sector | FP64 Lanczos, usual stop (Ritz change < 1e-12) | FP64 Lanczos run on (no stop test) | Refined |
|---|---|---|---|
| 36d Gamma S=0 | -15.781555118988914 (125 products) | -15.78155511899071 (steps 150-400, +-3e-14) | -15.781555118990717 |
| 36d M S=1 | -15.617365217332063 (226 products) | -15.61736521733658 (steps 250-500, +-2e-14) | -15.617365217336571 |
| 42b Gamma S=0 | -18.401988921805312 (245 products) | -18.401988921811768 (step 450; step 300: ...811757) | -18.401988921811768 |

The usual Lanczos stop leaves the energy 1.8e-12 (36d Gamma), 4.5e-12 (36d M) and 6.5e-12 (42b) above the converged
value: with gaps of 0.01-0.03 the Ritz value still falls by just under 1e-12 per step when the test stops it.  The
refined energies carry FP64 residuals of 1e-11 and agree with the Lanczos runs continued without a stop test.  The
48-site energy of `2026-12-05_kagome48-gs` used the same stop; that report estimates the remainder there.

Time.  An FP32 product is not faster than an FP64 one on H100: 36d 0.038 vs 0.020 s, 36d M 0.264 vs 0.118 s, 42b
(4 cards) 1.13 vs 0.78 s.  The FP32 path still uses cuBLAS grouped SGEMM, while FP64 uses the SM90 tensor-core kernels
(`2026-12-05_su2ed-tflops`); H100 has no FP32 tensor-core instruction (only TF32, about 1e-3 relative error).  42b:
refined run 688 s of products against 192 s for the FP64 Lanczos.  The method saves vector memory, not time.

## Option `cg32`: FP32 conjugate-gradient vectors (2026-12-06)

`cg32` keeps the four CG vectors and a copy of x in FP32 (the right-hand side is scaled to unit norm before the CG,
dot products are accumulated in FP64); x, w and r stay FP64.  Same jobs as above, FP32 Lanczos to 1e-8, CG to 1e-4:

| Sector | Cards | FP32 products (Lanczos, Ritz vector, CG) | FP64 products | Residual per FP64 product | Energy | Pool |
|---|---|---|---|---|---|---|
| 36d Gamma S=0 X0 | 1 | 387 (102, 101, 184) | 3 | 2.4e-4, 2.1e-8, 1.7e-12 | -15.781555118990713 | 1.01 GiB |
| 36d M S=1 X2 (2x2x2) | 1 | 682 (176, 175, 331) | 3 | 2.6e-4, 2.6e-8, 2.4e-12 | -15.617365217336571 | 3.16 GiB |
| 42b Gamma S=0 X0 | 4 | 654 (178, 177, 299) | 3 | 2.8e-4, 2.8e-8, 2.8e-12 | -18.401988921811768 | 131.3 GiB |

The energies agree with the FP64 Lanczos runs without a stop test to 3e-15, 9e-15 and 0.  Pool on 36d Gamma with the
looser settings below: 1.13 GiB with FP64 CG vectors, 1.01 GiB with `cg32`.  At 48 M S=1 the four CG vectors
would take 0.98 TB in FP32 instead of 1.96 TB in FP64; the FP64 products themselves are unchanged.

Stop rule.  The steps also end when one step lowers the residual by less than 10x, but only once the energy bound
|r|^2/(lambda_1 - theta) is below 1e-13 |theta|; the record says `converged`.  Without the bound condition (first
version of the rule) a run started from a poor Ritz vector stopped early and silently: 36d Gamma with FP32 Lanczos to
1e-4 and CG to 1e-2 went 2.6e-2 -> 3.3e-3 in its first step and ended there, 8e-4 above E0.  With the bound
condition the same run continues: residuals 2.6e-2, 3.3e-3, 2.2e-4, 1.8e-6, 1.7e-8, 1.6e-10 (six FP64 products, 342
FP32), energy -15.781555118990715; the run with the settings of the table is unchanged (three FP64 products,
1.7e-12).

## What it would take at 48 sites, M S=1

FP32 products fit on eight H100 (dry-plan peak 68.7 GB per card at 8x16x16, `2026-12-05_su2ed-tflops`); FP64 products
do not (130.8 GB).  This test kept x, w, r and the CG vectors in FP64 on the cards.  At 48 M S=1 the three FP64
products and the FP64 x, w, r would need host memory (491 GB per FP64 vector in all, two nodes of 928 GB) or cards
with more memory, and the CG vectors would be FP32.  Neither is tested here.

## Reproduce

From the repository root, `PYTHONPATH=src:explore/su2ed`:

```sh
python explore/su2ed/tflops/refine_fp32_fp64.py out.json 2 2 -2 4 0 G X0 1 1x1x1 1e-6 1e-4 1e-9 ref   # 36d Gamma S=0
python explore/su2ed/tflops/refine_fp32_fp64.py out.json 2 2 -2 4 1 M X2 1 2x2x2 1e-6 1e-4 1e-9 ref   # 36d M S=1
python explore/su2ed/tflops/refine_fp32_fp64.py out.json 2 3 -4 1 0 G X0 4 1x1x1 1e-6 1e-4 1e-9 ref   # 42b, 4 cards
python explore/su2ed/tflops/long_lanczos.py out.json 2 3 -4 1 0 G X0 4 1x1x1 450                     # FP64 Lanczos, no stop test
python explore/su2ed/tflops/refine_fp32_fp64.py out.json 2 2 -2 4 0 G X0 1 1x1x1 1e-8 1e-4 1e-9 cg32  # cg32 table rows
```

Arguments after the chunks: FP32 Lanczos tolerance, CG relative residual, FP64 residual target; `ref` adds the FP64
Lanczos of the same sector.  `refine_results.json` holds the records of the five refined runs (every correction step)
and the Ritz values of the three long Lanczos runs; `cg32_results.json` those of the `cg32` runs.
