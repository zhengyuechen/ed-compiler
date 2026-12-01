Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# YC8 single-slab lookup table (LUT) experiment (2026-11-26)

Input: YC8 56 spins, nup=28, K=0, D=2400, seed 0, the same as acceptance a test run and segment timing 4716960. The engine is copied from `gpu3e_accept/clean` (ed-compiler `5af17cc`); the 6 engine files were checked one by one against sha256. The lookup-table code is on ed-compiler branch `slab-lookup`; the commit hash is given at the end. Separate the cluster directory: `edc/yc8_slab_lut_20261126/tree`. Only the optional classes `1slablut`, `1slablutsplit` were added; the production default, the top-level engine files and the move kernels are unchanged.

## What changed

In the original `sl_build` / `sr_build`, each output thread has to do three things in turn before it starts accumulating:
- a binary search over the label offsets;
- one 64-bit division and modulo;
- a scan over the NT terms, followed by another binary search over the column segments.

All of these depend only on the plan, not on the vector. When each Product is built, the lookup-table variant first computes four tables on the host with numpy:
- one record per row: term t, source label and source row base;
- one record per column: segment sp and offset b;
- the corresponding table for the right side;
- one tile record per 256 consecutive outputs: output base, row index, column index, valid width.

The kernel only reads the tables. The e order, conditions and arithmetic of the CSR accumulation are identical to the original kernel, so the output is bit-identical. The tables take $32T_L+16\sum W_L+8\sum C+32T_R+8\sum R+24\sum W_R$ bytes of GPU memory, where $T_L=\sum_i W_{L,i}\lceil C_i/256\rceil$. In this case each Product needs at most 191 MB.

## 4717142: bitwise check (1 H100, <node>, 12 s)

`check_lut.py`: YC6 `(2,3)`, D=48, nup=8, with truncation occurring at the saturated D, covering every layer of every solve.
- The vectorised tables and the uploaded tables are byte-identical to the retained loop reference table `_tables_reference`.
- SL and SR are bit-identical to the original kernels: three sets of random vectors, plus artificially constructed terms with no match (which must write 0).
- 1slab, 1slablut and 1slablutsplit give identical energy, Rayleigh quotient, true residual, number of products (500) and per-pass trajectory. The nine-segment timing reconciles pass by pass.

820 PASS in total, 0 FAIL. Job script and logs are in `check_4717142/`.

## 4717143: three same-card pairs (1 H100, 4 cores, <node>, GPU `GPU-9e6b1556…`)

A = `1slabsplit` (original kernel plus timing), B = `1slablutsplit` (lookup table plus the same timing). Each was warmed up once, then three pairs were run in the order A B, B A, A B, each run as a separate process. The criteria were written into `lut_pair_assess.py` before the runs:
- energy, true residual, number of products (3716) and per-pass trajectory of all 8 runs agree exactly with 4716533;
- the nine-segment timing reconciles to within < 1e-6 s;
- slab time drops in all three pairs, and the median paired relative reduction is > 1%.

**Result: all passed, median reduction 44.96%.**

| Pair | Order | slab original | slab LUT | Difference | Relative reduction | Full round original / LUT | Process wall clock original / LUT | Host table build | upload original / LUT |
|---|---|---|---|---|---|---|---|---|---|
| 1 | original → LUT | 39.202 s | 21.577 s | −17.625 s | 44.96% | 100.64 / 94.51 s | 103.75 / 97.56 s | 10.58 s | 0.51 / 1.46 s |
| 2 | LUT → original | 39.203 s | 21.574 s | −17.629 s | 44.97% | 100.51 / 98.10 s | 103.87 / 101.32 s | 14.31 s | 0.51 / 1.47 s |
| 3 | original → LUT | 39.203 s | 21.577 s | −17.626 s | 44.96% | 100.88 / 100.36 s | 104.08 / 103.50 s | 15.90 s | 0.54 / 1.44 s |

Hot spots before and after (average over the three pairs; the original-variant numbers differ from 4716960 by less than 0.1%):

| Layer | Side | Calls | Original s | LUT s | Original per output | LUT per output | Speedup | Thread utilisation |
|---|---|---|---|---|---|---|---|---|
| 2 | left | 517 | 4.327 | 2.209 | 1.969e-11 | 1.005e-11 | 1.96× | 98.7% |
| 2 | right | 517 | 4.917 | 2.787 | 2.237e-11 | 1.268e-11 | 1.76× | 73.7% |
| 4 | left | 863 | 8.710 | 4.425 | 2.057e-11 | 1.045e-11 | 1.97× | 98.6% |
| 4 | right | 863 | 9.222 | 5.057 | 2.178e-11 | 1.194e-11 | 1.82× | 76.8% |
| 6 | left | 554 | 4.429 | 2.221 | 2.007e-11 | 1.006e-11 | 1.99× | 96.7% |
| 6 | right | 554 | 4.854 | 2.785 | 2.200e-11 | 1.262e-11 | 1.74× | 74.5% |

Full-round slab segments:
- left: 18.16 → 9.24 s; right: 19.70 → 11.00 s; hr: 1.34 s unchanged.
- gemm, layout and copy differ from the original by at most 0.07 s.
- Pool peak: 28.5–29.0 GiB (original) vs 28.7–28.9 GiB (LUT).

Ratio to the traffic model (layers 2 and 4, bandwidth taken from the measured `copy_out` of the same layer):
- left: original 1.68–1.75, LUT 0.86–0.92;
- right: original 1.86–1.91, LUT 1.05–1.08.

The left side is already below the traffic model, which shows that the model's assumption of 2.8 reads per output is too high. On the right side 23–26% of threads are idle, because tiles are aligned to label rows in units of 256 columns, while the width $W_R$ of many right labels is not a multiple of 256. In this job the `copy_out` bandwidth reading for layer 6 was unstable (1.7–2.6 TB/s), so its ratio is not used.

## The host table build eats most of the gain

slab saves 17.6 s per round, but the full round is only 6.1, 2.4, 0.5 s faster. The reasons:
- **Table build is slow:** `lut_build` takes 10.6–15.9 s per round, 22.0 s in the warm-up round, over 187 Products in total at 57–85 ms each.
- **It grows with D:** after saturation 1.15, 1.64, 1.85 s per pass, varying from round to round; the warm-up round also has a 7.9 s spike in pass 8.
- **Upload is slower:** uploading the tables adds about 0.95 s to upload.

Excluding the table build, the lookup-table variant takes about 84 s per full round, versus 100.5–100.9 s for the original.

Conclusions:
- By the pre-registered criteria, the kernel itself is a gain: slab 45% faster, which could save about 16% of the full round.
- The current host table build does not pay off, and it makes the full-round time unstable.
- The next step is either to move the table build to the device (a few small kernels expanded per label, expected at the ms level per Product), or to reuse the tables across solves when the plan is unchanged. On the right side, rows of narrow labels can be packed into the same tile to recover about 25% of the idle threads.

None of this has been done. The production default stays `1slab`.

## Reproduction

```bash
# the cluster, new directory edc/yc8_slab_lut_20261126/tree = working tree of branch slab-lookup (without .git)
cd ${EDC_ROOT}/yc8_slab_lut_20261126 && sbatch check_lut.sbatch        # 4717142
cd tree/bench/dmrg_gpu/slab_split && sbatch yc8_lut_pair.sbatch                             # 4717143
python lut_pair_assess.py ${EDC_ROOT}/gpu3e_accept/res/4716533/run_warm_s_s0_n28.json runs/4717143
```

Single run: `EDC_TREE=<tree> accept_run.py 5 4 2400 28 0 1slablut 0 out.json`; for the timing variant replace `1slablut` with `1slablutsplit`. Raw data are in `pair_4717143/`: JSON and logs of the 8 runs, `lut_pair_assessment.json`, `inputs.sha256`, Slurm logs.

Commit: `41d66c0` on ed-compiler branch `slab-lookup` (based on `c95b411`, not merged into main, not pushed to any remote).
