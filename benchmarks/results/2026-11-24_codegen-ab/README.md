# ED compiler: what code specialization is worth, and what layout and pre-storing are each worth (2026-11-24, Mac single thread)

**For a single ground-state solve, the first compilation of specialized code pays for itself.** On 24 sites the extra compile time is recovered after about 16 Hv, while one Lanczos needs 83; on 30 sites it pays back in less than 1. But when memory suffices, the speedup from "global connection pre-storing" (24 sites 25×, 30 sites 23×) is far larger than that from code specialization (1.4×).

Conditions: Apple M6 Mac mini, 1 thread (`OMP_NUM_THREADS=1`), clang `-O3 -mcpu=native`, FP64. Model: nearest-neighbour kagome Heisenberg (J=1), S_z=0, k=0, irrep X0, no spin flip.

- 24-site torus (2,0)×(0,4): sector dimension 85,376, group order 32.
- 30-site torus (2,−1)×(0,5): sector dimension 3,884,280, group order 40.

In both cases the stabilizer subgroup of "sublattice set T" is the whole group, so there is only 1 coset.

## 1. Code specialization: A (generic C kernel) vs B (C kernel generated for the lattice)

**Both versions do the same thing.** The algorithm, the lookup tables (representatives, phases, Lin indices, BITS/RANK/ST), the coupling arrays and the order of every floating-point operation are identical. B writes the following into the source code; A reads them from memory at run time:

- constants such as the number of sites and the mask widths (`NS W SH NR LB NH NUPC NB LOWB RESTM FULL`), and the loop bounds: number of cosets, number of bond families, whether there is an external field;
- the shift-and-mask groups of the coset permutation (24 sites: 1 group; 30 sites: 1 group);
- the shift-and-mask groups of the bond families (24 sites: 9, 6, 2 groups; 30 sites: 7, 6, 1 groups) and the flip mask of each bond;
- unrolling of the coset loop and the bond-family loop.

The byte table PTK of the K group elements is run-time data on both sides. B's generated source is about 100 lines, 9 kB; A is compiled only once and shared by all lattices.

**Checks.**

- 12 sites (2,0)×(0,2), all 16 sectors: A and B give bitwise identical Hv and the same ground-state energy.
- 24 and 30 sites: Hv bitwise identical on three random vectors (including accumulate mode); the representative bitmap and representative list that A rebuilds with its own kernel match B exactly.
- Lanczos energies and step counts are bitwise identical on both sides. Both sides use the same set of vector functions from B's library; the only difference is Hv.

| | 24 sites | 30 sites |
| --- | ---: | ---: |
| One Hv, A / B (median, interleaved timing) | 29.1 / 20.2 ms | 1545 / 1103 ms |
| A / B | 1.44 | 1.39 |
| One Lanczos, A / B | 2.43 / 1.69 s (83 Hv) | 196 / 141 s (126 Hv) |
| Ground-state energy (same on both sides) | −10.706149794059 | −13.208604901489 |
| Extra cost of B per lattice: generation + first compilation | 0.4 ms + 0.143 s | 0.4 ms + 0.145 s |
| Preparation of A per lattice: generating the lattice description | 0.05 ms | 0.05 ms |
| First compilation of A (needed only once for all lattices) | 0.16 s | 0.16 s |
| Table build (Python part, shared by both) | 5 ms | 8 ms |
| Representative bitmap + list, A / B | 7.0 / 5.6 ms | 278 / 245 ms |
| Number of Hv to break even | 16 | 0.3 |

24 sites was run twice; the results differ by less than 1%.

**Where B's advantage comes from (24 / 30 sites, changing only one part of A):**

| | 24 sites | 30 sites |
| --- | ---: | ---: |
| A | 29.2 ms | 1545 ms |
| A + constants and loop bounds hard-coded (shift-and-mask groups and flip masks still read from memory) | 24.0 ms | 1261 ms |
| B (everything written into the code) | 20.4 ms | 1108 ms |

Of the time A takes beyond B:

- constants and loop bounds account for 59% (24 sites), 65% (30 sites);
- unrolling shifts and masks into code accounts for the remaining 41%, 35%.

## 2. Same sector, three ways of handling connections

| | 24 sites | 30 sites |
| --- | --- | --- |
| Connections computed on the fly (sub, i.e. B) | Hv 20.2 ms; table 0.9 MiB; preparation 0.01 s; Lanczos 1.85 s | Hv 1172 ms; table 32 MiB; preparation 0.26 s; Lanczos 150 s |
| All connections pre-stored (sub stored) | Hv 0.82 ms; table 12.6 MiB; preparation 0.04 s; Lanczos 0.08 s | Hv 51.9 ms; table 674 MiB; preparation 2.07 s; Lanczos 7.6 s |
| Layout engine (glayout, CPU) | Hv 6.66 ms; table 4.6 MiB + buffers 5.1 MiB; preparation 0.10 s; Lanczos 0.56 s | Hv 159 ms; table 185 MiB + buffers 171 MiB; preparation 2.70 s; Lanczos 17.4 s |

- The three agree in energy to within 4×10⁻¹².
- The layout engine orders the basis differently, so the number of Lanczos steps differs accordingly (30 sites: 107 steps, the other two: 126 steps).
- Preparation times are with the compile cache already warm; the first compilation adds about 0.15 s.

## 3. Breakdown of one layout-engine Hv, and "local connection pre-storing"

**Breakdown method:** call glayout's CPU multiply step by step exactly as the engine does and time each segment, split into three steps:

- reorder: each layout element reads one number from the compressed rows;
- local bond operations: for each row, first compute the target rows, then apply them to all columns of that row;
- write-back: each compressed row reads back one number from each layout.

**New variants:** pre-store, for each row, the target row of every active bond and the diagonal term of that row, so that the local bond operations read the table directly instead of computing. Two storage schemes: one slot per bond (inactive bonds filled with −1), or only the active bonds (CSR). All three implementations give results bitwise identical to the engine.

| One Hv | 24 sites | 30 sites |
| --- | --- | --- |
| Current glayout | 7.02 ms = reorder 0.26 + local 6.61 (94%) + write-back 0.15 | 159 ms = reorder 14.1 + local 133.8 (84%) + write-back 10.9 |
| Local connections pre-stored, one slot per bond | 5.76 ms (local 5.35); extra table 8.8 MiB | 137 ms (local 111.5); extra table 174 MiB |
| Local connections pre-stored, active bonds only | **2.46 ms** (local 2.06); extra table **6.9 MiB** | **75.8 ms** (local 50.6); extra table **131 MiB** |
| Resident layout table / peak temporary buffers | 4.60 / 5.12 MiB | 185 / 171 MiB |

- Columns per row: 24 sites 1–10, 30 sites 1–16. Few columns can share "compute once, use for the whole row", so the local bond operations dominate, and reorder and write-back take only 6%–16%.
- The temporary buffers are two work arrays allocated once when the engine is built; the C kernel allocates no memory during the multiply.

**Compared with full pre-storing (30 sites):**

- Layout + active bonds only: one Hv 75.8 ms, resident tables 185 + 131 = 316 MiB, 487 MiB including buffers.
- Full pre-storing: one Hv 51.9 ms, resident table 674 MiB.

That is, about 72% of the memory at 1.46× slower. On 24 sites full pre-storing is both fast and small, and the layout route has no advantage.

## Conclusions

1. **Code specialization gains about 1.4×** and pays back within a single ground-state solve; about 60% of it comes from constants and loop bounds, about 40% from writing shifts and masks as code.
2. **When memory suffices, pre-storing global connections is 23–25× faster than computing them on the fly**, far beyond code specialization; in that case specialization only speeds up the one-time table build.
3. **The layout engine's time is mainly in the local bond operations** (24 sites 94%, 30 sites 84%), so doing "layout sharing + local connection pre-storing" first is the right direction. With only the active bonds stored, 24 sites is 2.85× faster and 30 sites 2.1× faster. On 30 sites it lies between layout and full pre-storing: about 72% of the memory, 1.46× the time. The bottleneck then moves to reorder and write-back (30 sites: 33%).

**Not measured:**

- only a single thread was measured; with multiple threads the effect of memory bandwidth will differ;
- only sectors with 1 coset were measured;
- 36 sites (full pre-storing needs tens of GiB) does not fit on the Mac.

## Files

- Code: `ed-compiler/bench/ed_codegen/`, including `generic_sub.py` (A), `ab.py`, `ablation.py`, `routes.py`, `glay_seg.py`.
- Output: in this folder, `ab_24_run1.json`, `ab_24_run2.json`, `ab_30.json`, `ablation_*.json`, `routes_*.json`, `layout_split_*.json`, `run_30.log`.
- Reproduce:

```bash
cd ed-compiler/bench/ed_codegen
```

```bash
OMP_NUM_THREADS=1 python ab.py out.json
```

```bash
OMP_NUM_THREADS=1 AB_QUICK=1 python ab.py out.json 2 -1 0 5 15 0
```

`ablation.py`, `routes.py`, `glay_seg.py` take the same arguments.
