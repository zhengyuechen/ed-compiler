# Engine version names

Each GPU DMRG version is named after its largest change (family prefix + change; renamed 2026-11-28, the old tags stay in
old logs and reports). Since 2026-12-07 the U(1) engine is one module, `edc/dmrg/gpu.py`: the versions marked "class" are
the layers the current default is built from; the others were removed and are in the git history (commit 9a5ae48 and earlier).

## U(1) layer DMRG on the GPU (`edc.dmrg.gpu`)

| version (logs) | old | largest change | now |
|---|---|---|---|
| `dmrg-solve` | gpu-v0 | layer solves on the GPU, moves and environments on the host | class `DMRGGPU` |
| `dmrg-svd-all` | gpu-v1a | every block factored on the GPU (slower; superseded) | class `DMRGGPU1` |
| `dmrg-svd` | gpu-v1 | large blocks factored on the GPU | class `DMRGGPU1b` |
| `dmrg-threads` | gpu-v1t | host BLAS threads set per phase | removed |
| `dmrg-env` | gpu-v2 | environments grown on the GPU | class `DMRGGPU2` |
| `dmrg-move` | gpu-v3 | moves between layers on the GPU | class `DMRGGPU3` |
| `dmrg-factor` | gpu-v3d | factorisation in the moves on the GPU too | removed |
| `dmrg-solve-log` | gpu-v3r | record of every layer solve (Krylov vectors, residual) | class `DMRGGPU3r` |
| `dmrg-factor-pick` | gpu-v3s | factorisation route chosen per block shape | removed |
| `dmrg-grouped` | gpu-v3g | layer products as grouped cuBLAS calls | class `DMRGGPU3g` |
| `dmrg-grouped-log` | gpu-v3gr2 | grouped products with the solve record | class `DMRGGPU3gr` |
| `dmrg-shared-slab` | gpu-v3gr2-1slab | S^L and S^R share one device block | class `DMRGGPU3g1slab`, **the default** |
| (branch lut-reuse) | 1slablutdev | slab lookup tables on the device | removed |
| `dmrg-solve-far` / `dmrg-grouped-far` | gpu-v0-far / gpu-v3g-far | the same engines with couplings two layers apart | `explore/kagome_gap/torus/gpu_far.py` |

## SU(2) layer DMRG (`explore/dmrg/su2_gpu.py`, `explore/kagome_gap/torus/su2_far.py`)

| version (logs) | old | largest change |
|---|---|---|
| `su2-solve` | su2-gpu-v0 | layer solves on the GPU |
| `su2-env` | su2-gpu-v1 | environments grown on the GPU |
| `su2-far-host` | su2-far-host | couplings two layers apart, host engine (reference) |
| `su2-far-solve` | su2-far-gpu-v0 | the same with layer solves on the GPU |
| `su2-far-stacked` | su2-far-gpu-v1-env(-farenv=dev-through=stacked) | through term as stacked GEMMs (default); `su2-far-slab`, `su2-far-ulayout`, `su2-far-loop` for the other forms (`FAR_THROUGH`, `FAR_BATCHED=0`), `+hostenv` with `FAR_ENV=host` |

Class names are unchanged (`DMRGGPU3g`, `SU2FarGPU1`, ...). Branch-only names (`gpu3ge`, ...) are renamed when those
branches are merged.
