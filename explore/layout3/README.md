# Three layouts of the state vector for one H x (prototype, 2026-11-22)

Idea from an outside suggestion (see `../outside-reply-3-checks/README.md`), written and measured as a separate
test. Nothing in the engines was changed.

- `layout3_proto.py`: kagome torus whose symmetry operations map every sublattice onto itself (translations, inversion,
  spin flip). H = H_AB + H_BC + H_CA; for each term the vector is repacked with the third sublattice's word as an orbit
  representative, the same pair operator acts on every spectator column, and the result is gathered back. The two
  conversions use stored index tables (4 bytes per entry), the cheapest they can be.
- Checks: 18 sites, product against the full S_z = 0 space 8e-16; GPU kernel against numpy 1.6e-16; ground-state energy and
  dimension equal to `SubEngine` (18 sites: -7.7637035958, 2,102; 36 sites: -15.8143340025 against -15.8143340026, 189,090,447).
- `layout3.sbatch`, `h100_job4665217.jsonl`: one H100, FP64, kagome 3x4 cells (36 sites), k = 0, trivial irrep of {E, C2},
  spin-flip even, 189,090,447 states.

| product | seconds | relative |
|---|---|---|
| existing engine, on the fly | 0.1383 | 1 |
| three layouts, stored conversion tables | 0.0542 (pack 0.0122, pair operators 0.0259, unpack 0.0129, scaling 0.0034) | 2.55 times faster |
| existing engine, stored connectivity | 0.0356 | 3.88 times faster |

Expanded layout: 266,958,930 entries, 41.2 % more than the compact vector on this cluster (22.8 % on 42b). Tables of the
prototype: 5.5 GB (29 bytes per row) plus two layout buffers of 2.1 GB; device pool 17.6 GiB in total.

Not measured: conversions computed on the fly (needed at 42 sites, where the tables would take about 320 GB), the
shared-memory tile variant of the pair operator, single precision, several GPUs. The prototype's set-up is numpy (168 s).

## Conversions computed inside the kernels (`layout3_fly.py`, a test run, same card type, cluster and sector)

No index table per vector entry: every layout entry finds its compact row, and every compact row its layout entry, from
tables of 2^Nc entries (representative of a spectator word, action of a group element on a sublattice word, ranks). Columns
whose spectator word has a stabiliser keep a bitmap with rank counters and one list of canonical words (60,955,055 of the
189,090,447 rows on this cluster). Check: 18 sites against the table version, 1.8e-16; 36 sites, E = -15.8143340025.

| product, 36 sites, one H100, FP64 | seconds | tables on the device | relative to the engine on the fly |
|---|---|---|---|
| existing engine, on the fly | 0.1382 | (pool 7.1 GiB with its vectors) | 1 |
| three layouts, stored conversion tables | 0.0542 | 5.5 GB | 2.55 times faster |
| **three layouts, conversions on the fly** | **0.0601** (pack 0.0216, pair operators 0.0259, unpack 0.0124) | **0.41 GB, 2.2 bytes per row** | **2.30 times faster** |
| existing engine, stored connectivity | 0.0356 | pool 41.8 GiB | 3.88 times faster |

Device pool of the on-the-fly version: 7.2 GiB (two compact vectors 3.0 GB, two layout buffers 4.3 GB, tables 0.4 GB).
Set-up 6.5 s (numpy), against 168 s for the table version.

Open for 42 sites (not done): the two layout buffers are each larger than the compact vector (94 GB against 77 GB on 42b),
so the three steps would have to run magnetisation class by magnetisation class (largest class of 42b: about 27 GB per
buffer), which needs an unpack driven from the layout side; several GPUs; the shared-memory tile variant of the pair
operator; single precision.

## In the engine (2026-11-22)

`edc_layout3.py` (top level) holds both versions and `Layout3Engine`; the model language takes `solve engine=layout3`
(`edc_cli.run_layout3`, example `examples/kagome36_layout3.edc`, test `test_layout3.py [gpu]`). It refuses everything it was
not measured for: other lattices, clusters with a point operation that exchanges the sublattices, couplings beyond J1,
sectors other than S_z = 0 / k = 0 / X0 / flip +1, more than one level. A test run (one H100): the test file with its GPU
part passes; the 36-site example gives E = -15.8143340029 (tol 1e-12, 174 products) with 0.0602 s per product.
