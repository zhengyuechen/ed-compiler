# Benchmark and Verification Drivers

Scripts in `bench/` are organized by function while keeping the repository regression runner and recorded reference data at the top level.

## Layout

| Path | Purpose |
|---|---|
| `regression.py` | Full repository test and reference-energy runner (`tests/test_*.py`, `explore/su2ed`, `explore/kagome_gap/torus`); supports `--quick`, `--only`, `--skip` |
| `ed/` | Exact-diagonalization benchmarks, XDiag comparisons, layout/execution selection checks, `LayoutEngine` pair/batch probes, multi-GPU and link transport benchmarks |
| `dmrg/` | Cylinder/torus DMRG contract & vector checks, GPU DMRG benchmarks (`gpu/`), multi-level comparisons (`levels/`), and opponent baselines (`opponents/`) |
| `ftlm/` | Full-sector finite-temperature Lanczos (FTLM) drivers, XXZ thermodynamics and post-processing (`thermo_run.py`, `thermo_post.py`, `thermo_xxz_report.py`), dynamical structure factor `sqw_xxz.py` |
| `spectra/` | Low-energy level scans (`levels_run.py`), spin/chirality probes (`probe_run.py`), spin correlations (`corr_full.py`, `corr_sym.py`), Ising effective Hamiltonians (`ising_eff.py`), dispersion curves |
| `compare/` | Cross-package comparison scripts (`summer/` for SciPy/TeNPy baselines) |
| `data/` | Recorded reference JSONL outputs from baseline benchmark runs |

Run commands from the repository root after `pip install -e .` (or with `PYTHONPATH=src`).

For the single-device accuracy, timing and memory pilot, see [Verified ED](ed/VERIFIED.md).

## Old-path to new-path mapping (for historical reports)

Historical reports in `benchmarks/results/` keep the original command paths used when those runs were recorded. Use this table to map any earlier path to its current location:

| Earlier path | Current path |
|---|---|
| `bench/dmrg_gpu/` | `bench/dmrg/gpu/` |
| `bench/dmrg_levels/` | `bench/dmrg/levels/` |
| `bench/dmrg_opponents/` | `bench/dmrg/opponents/` |
| `bench/summer_compare/` | `bench/compare/summer/` |
| `bench/dmrg_contract.py`, `bench/dmrg_vectors.py` | `bench/dmrg/` (`dmrg_contract.py`, `dmrg_vectors.py`) |
| `bench/auto_layout.py`, `bench/e2e_edc.py`, `bench/e2e_xdiag.jl`, `bench/e2e_xdiag_file.jl`, `bench/e2e_xdiag_opts.jl`, `bench/execution_cache.py`, `bench/execution_selection.py`, `bench/execution_workflow.py`, `bench/export_cluster_text.py`, `bench/glayout_batch.py`, `bench/glayout_batch_ab.py`, `bench/glayout_pair_ab.py`, `bench/glayout_pair_profile.py`, `bench/glayout_pairsh_ab.py`, `bench/glayout_unroll_check.py`, `bench/joint_layout_batch.py`, `bench/lanczos_peak.py`, `bench/layout_shards.py`, `bench/link_bench.py`, `bench/link_exchange_bench.py`, `bench/mgpu_stored.py`, `bench/models.py`, `bench/native_scalar_solve.py`, `bench/partial_bench.py`, `bench/probe_layout_block.py`, `bench/selection_workflow.py`, `bench/spinsym_xdiag.jl`, `bench/sub_host_cache.py`, `bench/sz_same_block_cpu.py`, `bench/verify_layout_selection.py`, `bench/verify_upstream.py` | `bench/ed/` (same file names) |
| `bench/ftlm.py`, `bench/ftlm_engine_ab.py`, `bench/thermo_run.py`, `bench/thermo_post.py`, `bench/thermo_xxz_report.py`, `bench/check_thermo_xxz.py`, `bench/xxz_lowk.py`, `bench/xxz_post.py`, `bench/sqw_xxz.py` | `bench/ftlm/` (same file names) |
| `bench/corr_full.py`, `bench/corr_sym.py`, `bench/corr_tools.py`, `bench/dispersion_gpu.py`, `bench/fig_ising_levels.py`, `bench/fig_probe.py`, `bench/ising_bench.py`, `bench/ising_compare.py`, `bench/ising_eff.py`, `bench/levels_compare.py`, `bench/levels_demo.py`, `bench/levels_run.py`, `bench/probe_post.py`, `bench/probe_run.py` | `bench/spectra/` (same file names) |
