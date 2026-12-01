Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# YC8 single-slab lookup table: repeat rate of index tables reused across local solves (step one, 2026-11-26)

Origin of the task: option B, to which the author replied "OK".
- Step one: count how many local solves in a complete sweep have exactly identical index tables.
- If the repeat rate is high, reuse tables across solves; if it is low, try building the tables on the GPU.

The code is on ed-compiler branch `lut-reuse`: `49b049d` (probe), `12bb60f` (sweep-numbering fix). The branch is based on `41d66c0` of `slab-lookup`, not merged into main. The production default is unchanged.

## Method

Job 4719595: 1 H100, <node>, 2 minutes.

The run uses `accept_run.py 5 4 2400 28 0 1slablutprobe 0` and goes through all 11 sweeps of YC8 D=2400. For each Product (i.e. each local solve) it records:
- the blake2b keys of the plan inputs on the left and right sides;
- the byte hash of the table after upload;
- table size and table-build time.

The run agrees exactly with reference 4716533: energies, true residuals, product counts and sweep-by-sweep trajectories are all the same, so the probe does not perturb the computation. Identical keys are equivalent to identical tables, with no counterexample in either direction, so the plan key can be used directly as the cache key.

Sweep numbering: `Rec.sweep_no` increases by 2 per sweep, so the original assessment script assigned half of the Products to the wrong sweep (the first assessment judged FAIL). After switching to ranking by order and reassessing, the result is PASS; see `lut_repeat_assessment_ranked.log`.

## Results

187 Products in the whole round, table build totalling 10.54 s.

| | Count | Table-build time saved |
|---|---|---|
| Identical to any earlier one (unlimited cache) | 67 / 187 (35.8%) | 2.77 s / 10.54 s (26%) |
| 1 GB LRU cache | 58 / 187 | 2.72 s |
| 0.25 GB LRU cache | 36 / 187 | 1.24 s |

Sweep by sweep (17 Products per sweep; sweeps 4–11 are already saturated at D=2400):

| Sweep | Identical to earlier | Saved | Identical to the same position in the previous sweep |
|---|---|---|---|
| 1 (D=600) | 0 | 0 | 0 |
| 2 (D=1200) | 1 | 0.005 s | 1 |
| 3–8 (D=2400) | 4–5 | 0.045–0.054 s (table build 0.73–1.16 s per sweep) | 2–3 |
| 9 | 7 | 0.35 s | 3 |
| 10 | 13 | 0.95 s | 8 |
| 11 | 17 | 1.15 s (all) | 16 |

The most expensive are the Products of layers 2, 4, 6:
- each table about 180 MB, table build 0.14–0.15 s;
- in sweeps 4–11, 11–12 different layouts appeared at each position.

The hits in sweeps 3–9 are all at the two ends of the chain (layers 0, 1, 7, 8), where the tables are only 0.1–3 MB, 5–19 ms. The reason is that in the first few sweeps after D saturates, truncation is still redistributing dimensions among the sectors, so the table layout changes every sweep; only by sweeps 9–11 are the sector dimensions stable and the tables start repeating for whole sweeps.

## Conclusion

Measured by table-build time, the repeat rate is low: this round could save only 26%, concentrated in the last two or three sweeps. Per the plan, the next step instead tests building the tables on the GPU, aiming to bring the roughly 10.5 s per round down to milliseconds.

Reuse only makes sense in long production sweeps at fixed D, since after convergence the hit rate approaches 100%. Once the GPU table build is done, whether to add reuse on top can be decided then.

## Reproduction

```bash
cd ${EDC_ROOT}/yc8_lut_reuse_20261126/tree/bench/dmrg_gpu/slab_split && sbatch yc8_lut_probe.sbatch   # 4719595
python lut_repeat_assess.py runs/4719595/probe.json ${EDC_ROOT}/gpu3e_accept/res/4716533/run_warm_s_s0_n28.json
```

Raw data in `probe_4719595/`: probe JSON, run log, the two assessment outputs, `inputs.sha256`.

## Step two: building the tables on the GPU (`1slablutdev`)

Code: `f49d5dd` on ed-compiler branch `lut-reuse`, optional versions `1slablutdev` and `1slablutdevsplit`; the production default is still `1slab`.

Method:
- The table contents are exactly the same as the host numpy version, now filled on the card by three kernels per side: tile, row, column, with each thread filling one entry.
- Each thread first locates its label by binary search, then matches entry by entry and looks up segments by the same rules as the host code.
- The host prepares only a small amount of metadata per label, packed and uploaded in one go.

### Check (4719872, 1 H100, 12.7 s)

1001 PASS, 0 FAIL:
- For every layer and both sides of every solve in the complete YC6 schedule: the GPU-built table has the same dtype, shape and bytes as the host `_tables`. Both paths, reusing the Product's existing device arrays and uploading separately, were checked.
- Artificially constructed edge cases all identical: zero-width segments, no matching entries, partial tiles and wide labels spanning several tiles, empty slabs of zero height or zero width.
- `1slab`, `1slablut`, `1slablutdev`, `1slablutdevsplit` have identical true residuals, product counts and sweep-by-sweep trajectories; segment-timing reconciliation passes.

### Whole-round acceptance (4719873, 1 H100, <node>)

Setup:
- Run command: YC8 `accept_run.py 5 4 2400 28 0 <version> 0`.
- Three versions: A = `1slab` (production), B = `1slablut` (host table build), C = `1slablutdev` (GPU table build).
- One warm-up each, then three rounds in the orders ABC, CAB, BCA, each run a separate process.
- The criteria were written into `lut_dev_assess.py` before the runs.

**Result: all criteria pass.**
- All 12 runs agree exactly with 4716533.
- C's table-build time is below 0.5 s every time.
- C is faster than A in every round, with median paired reduction 17.2% (the criterion requires more than 1%).

| Round | Order | A full run | B full run | C full run | C vs A | B table build | C table build |
|---|---|---|---|---|---|---|---|
| 1 | A B C | 100.23 s | 95.09 s | 83.00 s | −17.2% | 11.39 s | 0.280 s |
| 2 | C A B | 99.67 s | 93.89 s | 82.50 s | −17.2% | 10.59 s | 0.289 s |
| 3 | B C A | 99.93 s | 93.73 s | 82.60 s | −17.3% | 10.47 s | 0.285 s |

Other metrics:
- Process wall clock: A 102.8–103.6 s, C 85.8–86.3 s.
- slab: A 38.9–39.2 s, B and C both 21.5–21.6 s; the lookup-table kernel is unchanged.
- upload: C is back to 0.54–0.56 s, the same as A; B is 1.42–1.57 s.
- Pool peak: all three versions at 28.6–29.1 GiB.

**Conclusions:**
- Table build drops from 10.5–11.4 s per round to 0.28–0.29 s.
- The step-one prediction "about 84 s excluding the table build" has materialised: full run about 100 s → 82.5–83.0 s.
- GPU memory does not increase.
- The production default is still `1slab`. Switching the default to `1slablutdev` and merging into main requires notifying and getting approval first.

Reproduction:

```bash
cd ${EDC_ROOT}/yc8_lut_reuse_20261126/tree/bench/dmrg_gpu/slab_split && sbatch check_lut_dev.sbatch                                  # 4719872
cd ${EDC_ROOT}/yc8_lut_reuse_20261126/tree/bench/dmrg_gpu/slab_split && sbatch --dependency=afterok:<check job id> yc8_lut_dev.sbatch   # 4719873
```

Raw data in `check_4719872/` and `accept_4719873/`: JSON and logs of the 12 runs, `lut_dev_assessment.json`, `inputs.sha256`.
