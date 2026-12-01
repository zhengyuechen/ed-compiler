# Large-scale ED / DMRG timing literature: the next set of comparison targets (2026-11-30)

Background: the author asked which other packages / papers have done large-scale calculations that we could compare against. This document is a candidate list; no calculation has been started yet.

The literature survey was done by a subagent: it only downloaded arXiv PDFs to read and did not run any downloaded code. Each entry states how much was read:
- **Full text**: the whole paper was read;
- **Sections**: only the relevant tables and paragraphs were read;
- **Abstract**: only the abstract was read.

The "our estimate" column in the table below is extrapolated from speeds we have measured; it is not a measurement.

## 1. Already compared (11-21 to 11-28)

- XDiag 0.6: compared on the same machine at 36 sites; the numbers in Tables 1 and 2 of its paper were also checked.
- lattice-symmetries: chain 40, chain 42.
- The kagome 36 FTLM benchmark of Ghassemi Tabrizi & Kühne, run on the same H100: ours 236 s, theirs 1616 s.
- ITensorMPS.jl (CUDA), TeNPy, block2, SciPy.

## 2. Large-scale calculations with published timings

| Paper (how much was read) | Problem | Their hardware and time | Can we do the same problem |
|---|---|---|---|
| Wietek & Läuchli, PRE 98, 033309 (2018) (full text, Table I) | triangular 48, Γ.A1.even, |G|=1152, block 2.8×10¹⁰ | Sekirei 3456 cores, 399 s per multiply, memory 2.5 TB | Yes. One FP32 vector is 112 GB; two vectors are tight on 4×H100, ample on 8×H200. Estimated 7–8 s per multiply (4 GPUs). Ground state for comparison −26.8129452715 |
| same as above | kagome 48, Γ.A1.even, block 8.4×10¹⁰ | Hydra 10240 cores, 258 s per multiply | In the S_z basis one FP32 vector is 336 GB; only 8×H200 can hold it. Via su2ed the S=0 Γ block is about 6.7×10⁹ (FP64 54 GB), which fits on one 4-GPU node, but the point-group product has to be completed first. Ground state for comparison −21.0577870635 |
| same as above | square lattice 48, block 8.3×10¹⁰ (VSC3 8192 cores, 1241 s); square lattice 50, block 3.2×10¹¹ (3456 cores, 3304 s, 15.5 TB) | — | square lattice 50 does not fit |
| Wietek, Capponi, Läuchli, PRX 14, 021010 (2024) (full-text search) | complete low-energy spectrum of triangular J1–J2 at 48 sites | about 2500×10^4 CPU core-hours (PRACE) | Only the Γ sector fits; low-symmetry momentum blocks go up to 3.4×10¹¹ |
| Läuchli, Sudan, Moessner, PRB 100, 155142 (2019) (full-text search) | kagome 36/42/48, sectors up to about 5×10¹¹ | core counts and times not given | Can only compare energies |
| Ghassemi Tabrizi & Kühne, arXiv:2607.17429 (2026) (full text) | square lattice 5×8, M=0, FTLM. |G|=320, 56 blocks, largest block 1.72×10⁹; 24 random vectors × 60 steps per block | One B200: 36 h in total, peak GPU memory 149.1 GB. Ground state −25.6505 | Yes, with the existing FTLM workflow. Estimated on one H100: 10–20 h; with 4 GPUs in parallel: 3–5 h. The 5×8 rectangular cluster has to be built first. The code is open source (MATLAB, Apache-2.0); running their program on our GPUs requires their batched streaming table-read mode |
| Schnack, Schulenburg, Richter, PRB 98, 094423 (2018) (sections) | kagome 42 all-sector FTLM, largest sector 3.67×10¹⁰ | SuperMUC, about 5×10⁶ core-hours; about 10400 cores for the largest sector | With the full symmetry group, blocks are at most about 9.2×10⁹ (FP64, 4×H100). About 10¹⁵ "state × multiply" operations in total, on 4×H100 about 3 days (assuming 100 steps) |
| Bernaschi et al., CPC 298 (2024) (ED part) | transfer matrix of the two-dimensional transverse-field Ising spin glass, 3.4×10¹⁰, no symmetry | 256 A100s, about 20 s/step (FP64) | On 4×H100, FP32 fits (two vectors, 275 GB), but needs a new kernel without S_z conservation |
| Nakano & Sakai, arXiv:2209.13105 (full text) | Shastry–Sutherland 48, S_z only, 3.2×10¹³ | Fugaku 65,536 nodes, no time given | Not feasible, and there is no time to compare against |
| Honecker et al., arXiv:2601.14380 (2026) (sections) | square lattice J1–J2 up to 52 sites, only at m ≳ 1/2 | spinpack, no time given | The S_z=13 block is 3.05×10⁹ and fits on one H100; usable only as a demonstration of "extending to lower S_z" |
| HΦ, CPC 217 (2017) and CPC 298 (2024) (sections) | kagome 36 without S_z conservation, 2³⁶ complex states, 3.8 TB | about 400 steps/hour; measured up to 32,768 cores on the K computer | They use no lattice symmetry, so the comparison is not like-for-like |
| SPINPACK (website) | kagome 42 submatrix 3.67×10¹⁰ (about 10400 cores); square lattice 42 (1.6×10⁹, 23 nodes, 250 h, 2008) | — | One sector could be compared with ours on the cluster CPU nodes, but the timing data are old |
| DanceQ (2025), QS³ (2022), arXiv:2605.26261, Schnack arXiv:2607.25585 | — | none has large-scale timings, or the problems are small | Not used as comparison targets |
| Shrivastava & Basu, arXiv:2611.19801 (2026) (first part) | GPU DMRG: triangular XC6 (144 sites) and square lattice YC6–10, J1–J2 | their own CUDA code, no symmetry: on H200 at D=1536, 42.6 s per sweep. ITensorMPS U(1) on H100 up to D=4608 | We could run their MIT-licensed code on the same H100. But we have already beaten ITensorMPS CUDA, so the novelty is limited |
| Menczer et al., PRB 109, 195148 (2024) (paragraphs) | two-dimensional fermion DMRG, 8×A100 | code not public, and no spin models | Not comparable |

No paper from 2025–26 was found with full-sector ED beyond 48–50 sites. This is only a search result, not an exhaustive survey.

## 3. Recommended order

1. **Triangular 48 Γ ground state** vs Wietek–Läuchli 2018 (3456 cores, 399 s per multiply).
   - Run with the existing S_z + space-group engine on 4×H100 or 8×H200; the energy must agree to 10 digits.
   - Risks: whether two FP32 vectors plus the tables fit into the 4 GPUs (320 GB in total), and the multi-GPU speed at |G|=1152.
2. **Square lattice 5×8 all-block FTLM** vs Ghassemi Tabrizi–Kühne 2026 (B200, 36 h).
   - The opponent is the newest GPU code, and the comparison is on the largest problem it has published; all needed features already exist.
   - Estimated 10–20 H100-hours.
3. **kagome 48 ground state (su2ed)** vs Wietek–Läuchli 2018 and Läuchli–Sudan–Moessner 2019 (10240 cores).
   - Highest physics value, but the point-group product and multi-GPU support have to be completed first, and how su2ed scales from 36 to 48 sites is still unknown.
4. **kagome 42 all-sector FTLM** vs Schnack 2018 (5×10⁶ core-hours). About 3 days on 4×H100.
5. Transverse-field Ising transfer matrix (needs a new kernel), and the DMRG comparison with Shrivastava–Basu: later.

## 4. Verification status

- I checked against the 11-22 methods-comparison report: Wietek–Läuchli Table I, Ghassemi Tabrizi–Kühne 2607.17429's 36 h / 149 GB, and XDiag Table 2; these numbers agree with what the subagent read.
- Schnack 2018's 5×10⁶ core-hours, Bernaschi 2024, Shrivastava–Basu 2026 and Honecker 2026 were read only by the subagent; I did not re-check the originals.
