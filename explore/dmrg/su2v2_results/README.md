# su2_gpu_v2.patch acceptance (2026-11-26, night shift)

Status: accepted as a **tested optional configuration**, not as the production default.  Production stays
`SU2GPU_VERSION=1` (SU2GPU1); the shared `explore/dmrg/su2_gpu.py` is unchanged.  The patch was applied only in the
independent the cluster copy `edc/su2v2_accept/patched` (default version kept at 1).

Tested configuration: **SU2GPU2 with device expansion and host SVD** — the patch's class with
`SU2GPU2.min_cols` set above every block width (e.g. `1000000000`; in `su2v2_bench.py` via `SU2V2_MINCOLS`), so that
every block of the moves is factorised by the batched host SVD and none by the device Cholesky-QR2.

| YC6 7 rings (60 spins), K = 0 | v1 (production) | patch default (device Cholesky-QR2) | device expansion + host SVD |
|---|---|---|---|
| time to E - E_ref <= 1e-5, D = 450 S = 0 / S = 1 | 102.6 s / not reached | 125.1 s / 205.5 s | 60.1 s / 71.3 s |
| time to E - E_ref <= 1e-5, D = 600 S = 0 / S = 1 | 151.3 s / 219.0 s | 134.7 s / 243.1 s | 64.2 s / 84.4 s |
| whole schedule (450 S0, 450 S1, 600 S0, 600 S1) | 133.7, 149.9, 209.9, 222.9 s | 174.1, 221.1, 266.5, 264.3 s | 69.0, 73.8, 81.3, 87.9 s |

Checks: 18-spin YC6 (2 rings + tail) solve, left / right moves with and without expansion, state read after solve,
deterministic sweep v1 vs v2 (default thresholds and forced device factorisation): all within 1.1e-14 (JSON `failed` empty,
a test run).  Final centre-tensor residuals 0.95-2.0e-6 in all versions; pool peaks 2.75-7.28 GB.

Caveats: SU2GPU2 keeps the solved vector on the device; the host tensor at the centre is stale between `solve(r)` and the
next move (callers that read `eng.T[r]` there get the old tensor).  The random sketches use `cp.random`, so v1 and v2
trajectories differ (compare times to a common precision, not sweep by sweep).  Next bottleneck of the tested
configuration at D = 600: Product plan construction on the host (26 s of 74 s).

Raw data: `time_to_precision.txt` here (from `../su2v2_table.py`); the cluster `edc/su2v2_accept/out/` (bench_*, hs_*,
check18*); a test run; versions clean git 9b3177f (su2_gpu.py sha256 565a6e1c), patched sha256 c1dd9102,
patch sha256 12390d03.
