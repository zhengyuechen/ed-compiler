# Engine version names

Renamed 2026-11-28: each version is named after its largest change (family prefix + change). Old names stay valid as file names
(the old module file is a one-line alias that returns the new module) and in old logs; this table maps them.

## Which GPU DMRG engine to use

- **Current production default (`dmrg-shared-slab`):** `edc_dmrg_sharedslab.DMRGGPU3g1slab` (grouped cuBLAS products with shared `S^L`/`S^R` device slab, optional `trlan=(12, 4)` FP32 Krylov basis).
- **LUT / device-table variant:** `edc_dmrg_gpu3g1slab_lut.DMRGGPU3g1slabLUTDev`.
- **Evolutionary base chain (inherited by newer engines):** `edc_dmrg_gpu` -> `edc_dmrg_devenv` -> `edc_dmrg_devmove` -> `edc_dmrg_grouped` -> `edc_dmrg_groupedlog` -> `edc_dmrg_sharedslab`. Extend the current top engine rather than adding features to earlier layers.
- **Legacy one-line compatibility aliases (do not use in new code):** `edc_dmrg_gpu2.py`, `edc_dmrg_gpu3.py`, `edc_dmrg_gpu3g.py`, `edc_dmrg_gpu3g1slab.py`, `edc_dmrg_gpu3gr.py`, `edc_dmrg_gpu3r.py`, `edc_dmrg_gpu3s.py`.

## U(1) layer DMRG on the GPU (`edc_dmrg_*`)

| version (logs) | old | largest change | file (old file kept as alias) |
|---|---|---|---|
| `dmrg-solve` | gpu-v0 | layer solves on the GPU, moves and environments on the host | `edc_dmrg_gpu.py` |
| `dmrg-svd-all` | gpu-v1a | every block factored on the GPU (slower; superseded) | `edc_dmrg_gpu.py` |
| `dmrg-svd` | gpu-v1 | large blocks factored on the GPU | `edc_dmrg_gpu.py` |
| `dmrg-threads` | gpu-v1t | host BLAS threads set per phase | `edc_dmrg_devenv.py` (was `edc_dmrg_gpu2.py`) |
| `dmrg-env` | gpu-v2 | environments grown on the GPU | `edc_dmrg_devenv.py` |
| `dmrg-move` | gpu-v3 | moves between layers on the GPU | `edc_dmrg_devmove.py` (was `edc_dmrg_gpu3.py`) |
| `dmrg-factor` | gpu-v3d | factorisation in the moves on the GPU too | `edc_dmrg_devmove.py` |
| `dmrg-solve-log` | gpu-v3r | record of every layer solve (Krylov vectors, residual) | `edc_dmrg_solvelog.py` (was `edc_dmrg_gpu3r.py`) |
| `dmrg-factor-pick` | gpu-v3s | factorisation route chosen per block shape | `edc_dmrg_factorpick.py` (was `edc_dmrg_gpu3s.py`) |
| `dmrg-grouped` | gpu-v3g | layer products as grouped cuBLAS calls | `edc_dmrg_grouped.py` (was `edc_dmrg_gpu3g.py`) |
| `dmrg-grouped-log` | gpu-v3gr2 | grouped products with the solve record | `edc_dmrg_groupedlog.py` (was `edc_dmrg_gpu3gr.py`) |
| `dmrg-shared-slab` | gpu-v3gr2-1slab | S^L and S^R share one device block | `edc_dmrg_sharedslab.py` (was `edc_dmrg_gpu3g1slab.py`) |
| `dmrg-solve-far` / `dmrg-grouped-far` | gpu-v0-far / gpu-v3g-far | the same engines with couplings two layers apart | `explore/kagome_gap/torus/gpu_far.py` |

## SU(2) layer DMRG (`explore/dmrg/su2_gpu.py`, `explore/kagome_gap/torus/su2_far.py`)

| version (logs) | old | largest change |
|---|---|---|
| `su2-solve` | su2-gpu-v0 | layer solves on the GPU |
| `su2-env` | su2-gpu-v1 | environments grown on the GPU |
| `su2-far-host` | su2-far-host | couplings two layers apart, host engine (reference) |
| `su2-far-solve` | su2-far-gpu-v0 | the same with layer solves on the GPU |
| `su2-far-stacked` | su2-far-gpu-v1-env(-farenv=dev-through=stacked) | through term as stacked GEMMs (default); `su2-far-slab`, `su2-far-ulayout`, `su2-far-loop` for the other forms (`FAR_THROUGH`, `FAR_BATCHED=0`), `+hostenv` with `FAR_ENV=host` |

Class names are unchanged (`DMRGGPU3g`, `SU2FarGPU1`, ...). Branch-only names (`gpu3ge`, `1slablutdev`, ...) are renamed when those
branches are merged.
