Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# SU(2)-native symmetry projection measurement (2026-11-26)

Code: ed-compiler branch `su2-sym` (based on main `0c39faa`), measurement code `dd4a5a5`, final README `b7af4b0`, not merged into main.
Entry: `edc_su2_sym.py STATE.pkl out=res.json device=gpu energy=1 ops=T,P`; check scripts in `explore/kagome_gap/torus/su2sym/`.
Independent the cluster copy: `edc/su2_sym/tree` (the `COMMIT` file records the commit), run directory `edc/su2_sym/runs/`. Stored states read-only: `kagome_gap/states/s6su2/`.

## Method

The stored state stays in (2j, k) multiplets throughout. ⟨T⟩ and ⟨PT⟩ use a "zipper" contraction: the bra walks inward from layer 0, the ket walks outward from the ghost end, and the environment carries one ghost spin leg. ⟨1⟩ and ⟨P⟩ use a same-direction contraction. H takes the term table of `SU2ModelFar` (the same Hamiltonian as used by DMRG) and acts on the bra side. The coupling coefficients of each step are obtained by contracting explicit CG tables and then projecting onto orthonormal standard tensors; the projection residual is required to be < 1e-10 (measured 3.3e-16). The layer map F is obtained by projecting the physical site permutation (T: y → y+2, across the boundary x → x−t; P: `lat.P`) onto the layer multiplet basis.

Deviations that appeared during checking and have been fixed:
- **Job script**: `nvidia-smi -i` used the physical card number, and the device could not be found inside the job's cgroup; `-i` was removed.
- **PT vs TP**: on 48 sites, as site permutations, PT = T1² TP. On the K=0, 2 sectors the phase is 1, so the two commute; the check now decides per sector.
- **Complex phases**: at c=4, the intra-layer translation carries a ±i phase at k=1, 3; the layer map was changed to a complex matrix.
- **Reference tool**: the U(1) reference for 24 sites S=1 now uses the current `su2_to_u1.py` (md5 b1333883, read-only). The HEAD version raises an error on labels that become unreachable after the ghost projection.

## Three gates

| Gate | Job | Content | Result |
|---|---|---|---|
| 1 | 4717168 (7:46) | 24 sites, S=0/1, K=0/1, D=12/200; against the U(1) tool and explicit full vectors (independently constructed permutation + sparse H) | all 485 items pass; max difference ⟨T⟩ 8.4e-15, ⟨P⟩ 7.5e-15, ⟨PT⟩ 1.4e-14, ⟨H⟩ 7.6e-14, ⟨HT⟩ 1.2e-13; on the full vectors T²=P²=1, [H,T]=0 |
| 2a | 4717166 | 48, S=1 K=2 D=500, against the full-precision archive | ⟨T⟩ difference 3.5e-18, E+ 1.7e-14, E− 1.8e-14, ⟨HT⟩ 9.6e-17 |
| 2b | 4717171 | 48, D=2000, against the archive | ⟨T⟩ difference 2.2e-17; w± difference 4.6e-7 (archive 6 digits); E+ difference 2.8e-9, E− difference 2.3e-9 (archive 8 digits) |
| 3 | 4717179 (3:25) | 48, D=3000, against 4716770 (CPU, 2 h 19 min) and the GPU parity archive | all pass, see table below |

## The 3000 rung (t48_S1K2_c3_D3000.pkl)

| Quantity | SU(2)-native | Archive | Difference |
|---|---|---|---|
| ⟨T⟩ | 0.008297410585077995 | 0.008297410585078026 | −3.1e-17 |
| M half (T=+1, q2 ∈ {0, 1/2}) weight | 0.504148705292539 | 0.504149 | — |
| M half energy | −20.825615272495313 | −20.82561527 | −2.5e-9 |
| Λ half (T=−1, q2 ∈ {1/4, 3/4}) weight | 0.495851294707461 | 0.495851 | — |
| Λ half energy | −20.822953354415958 | −20.82295335 | −4.4e-9 |
| ⟨P⟩ | 0.9999325884322597 | 0.9999325884322641 | −4.4e-15 |
| ⟨PT⟩ | 0.008297339255772036 | 0.008297339255772104 | −6.8e-17 |
| ⟨H⟩ (zipper) | −20.82429535696926 | stored state −20.824295356969266 | 6e-15 |

- Four classes of weights: T+P+ 0.50413183, T−P+ 0.49583446, T+P− 1.69e-5, T−P− 1.68e-5.
- Reconstruction: w₊ + w₋ = 1, w₊E₊ + w₋E₋ = ⟨H⟩ (difference 0).
- Numerical precision: ⟨T⟩ spread across cuts 6.9e-18, ⟨P⟩ 3.3e-16, ⟨HT⟩ 1.4e-16.
- Time and GPU memory: measurement 201 s, of which ⟨HT⟩ 153 s and ⟨H⟩ 33 s; in-use GPU memory peak 5.73 GiB, pool reserved peak 5.77 GiB, nvidia-smi sampled peak 7441 MiB (including the CUDA context).
- Comparison with the old tool: the GPU tool with U(1) expansion runs OOM at the 3000 rung at 81.8 GB; the CPU version uses 400 GB and 2 h 19 min.
- Scaling: the in-use GPU memory peaks for D=500 / 2000 / 3000 are 0.16 / 2.55 / 5.73 GiB, measurement times 165 / 191 / 201 s. The time is spent mainly in Python scheduling.

## The K=0 3000 rung (t48_S1K0_c3_D3000.pkl, a test run)

- ⟨T⟩ = 0.013261689664970195, ⟨P⟩ = −0.9998988366396561, ⟨PT⟩ = −0.013262030689093058. Compared with the GPU parity archive, the differences are 5.5e-17, 3.6e-15 and — respectively.
- T=+1 half: weight 0.5066308448, energy −20.81936514034.
- T=−1 half: weight 0.4933691552, energy −20.81681386699.
- Comparison with physics-line CPU a test run (the same state, U(1) expansion + certification-line projection, 8 h 12 min, job COMPLETED):
  - ⟨T⟩: 0.01326168966497026 vs 0.013261689664970195, difference 6.5e-17.
  - T=+1 half: weight 0.506631 / energy −20.81936514; difference from this tool −2e-7 (weight, 6 digits), −3e-10 (energy, 8 digits).
  - T=−1 half: weight 0.493369 / energy −20.81681387; differences −2e-7, 3e-9.
  - Original-state energy −20.8181064208 vs −20.818106420760547, within 10 digits; the reconstructions close on both sides.
  - Time: CPU 8 h 12 min; this tool 3 min 33 s on one H100.
