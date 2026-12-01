# Imported timing results

Copies made on 2026-11-30 of engine speed and memory results that live outside this folder (decision of 2026-11-30: copy the timing-related results). The originals stay where they are and are not maintained here; every copied Markdown file starts with a "Copy of" or "Excerpt of" line. Chinese text in the copies was translated to English; numbers, job ids, hashes and paths are unchanged.

Rules: reports (.md, .txt), logs up to 1 MB, data files (.json, .jsonl, .csv, .tex) and figures up to 5 MB. Not copied: .npz/.npy/.pkl states, scripts and job files (.py, .sbatch, .sh, .edc inputs), archives and patches, checksum lists, compiled-kernel caches, anything over the size limits. In folders that mix physics and timing, data files without any time or memory field and physics figures were not copied, and long reports were copied as excerpts of their timing sections. "Files" counts the copied files, plus the provenance README written for folders that had none.

| Copy | Original (relative to (internal)) | What it measures | Files | Skipped and why |
|---|---|---|---:|---|
| [2026-11-22_dmrg-restart](2026-11-22_dmrg-restart/) | research/(internal) | layer-DMRG run times (YC6 54, YC6 long, YC8 48) and block2 SU(2) time | 5 | 1 physics figure; 19 type .npz |
| [2026-11-22_gap-certificate](2026-11-22_gap-certificate/) | research/(internal) | cost of the 12- and 18-site triplet-gap certificates (e.g. 18-site upper bound 241.68 s, a test run) | 33 | 3 no timing/memory field (physics data); 10 type .npz; 12 type .sbatch |
| [2026-11-22_kagome-application-example](2026-11-22_kagome-application-example/) | research/(internal) | cost table of the kagome application example (thermodynamics, spectra, correlations, probes) on the Mac and H100 | 1 | none (single file) |
| [2026-11-22_kagome-dmrg](2026-11-22_kagome-dmrg/) | research/(internal) | first layer-DMRG timings (YC6 60 benchmark, YC6 54 scans) | 8 | none |
| [2026-11-22_kagome36-scan](2026-11-22_kagome36-scan/) | research/(internal) | edc_cli scan times on the 36d torus, method family vs points | 17 | 10 type .edc; 1 type .sbatch |
| [2026-11-22_ring-dmrg](2026-11-22_ring-dmrg/) | research/(internal) | ring DMRG timings and block2 / TeNPy comparison | 7 | none |
| [2026-11-23_b2-compare](2026-11-23_b2-compare/) | research/(internal) | block2 SU(2) vs our SU(2) DMRG times | 13 | 3 type .py; 1 type .sbatch |
| [2026-11-23_dmrg-cpu64](2026-11-23_dmrg-cpu64/) | research/(internal) | CPU DMRG on 64 cores: ours vs block2, time to 1e-3/3e-4/1e-4 J | 53 | none |
| [2026-11-23_dmrg-gpu](2026-11-23_dmrg-gpu/) | research/(internal) | GPU DMRG rounds 1-2 vs ITensor, per-run times and peak GPU memory | 113 | 18 type .done; 1 type .running; 1 type .sbatch |
| [2026-11-23_dmrg-gpu-cap](2026-11-23_dmrg-gpu-cap/) | research/(internal) | GPU DMRG v3r whole-run times and pool peaks at the Krylov cap | 5 | none |
| [2026-11-23_dmrg-gpu-mem](2026-11-23_dmrg-gpu-mem/) | research/(internal) | GPU DMRG v3 memory traces | 23 | none |
| [2026-11-23_dmrg-gpu-r3](2026-11-23_dmrg-gpu-r3/) | research/(internal) | GPU DMRG round 3 (v3) times and peaks | 59 | 7 type .done |
| [2026-11-23_dmrg-levels](2026-11-23_dmrg-levels/) | research/(internal) | same stored state on CPU vs H100: per-layer product and solve times | 32 | none |
| [2026-11-23_kagome-gap](2026-11-23_kagome-gap/) | research/(internal) | first YC6/YC8 GPU DMRG run times, block2 SU(2) runs, residual comparison, ed24 routes | 72 | 1260 compiled-kernel cache; 4 no timing/memory field (physics data); 4 physics figure |
| [2026-11-23_kagome36-probes](2026-11-23_kagome36-probes/) | research/(internal) | probe-tool runs on the 36-site torus incl. two layout-engine timing runs | 17 | 3 no timing/memory field (physics data); 1 physics figure |
| [2026-11-23_outside-reply-dmrg-reuse](2026-11-23_outside-reply-dmrg-reuse/) | research/(internal) | our timing checks of an outside state-reuse proposal | 7 | 17 outside the timing subset |
| [2026-11-23_second-state](2026-11-23_second-state/) | research/(internal) | run times of second-state methods (Ritz, mirror, pair) | 46 | 2 type .sbatch |
| [2026-11-23_su2-dmrg](2026-11-23_su2-dmrg/) | research/(internal) | first SU(2) DMRG run logs (GPU, CPU reference) | 6 | none |
| [2026-11-24_b2-vs-jk](2026-11-24_b2-vs-jk/) | research/(internal) | (j,k) SU(2) kernel vs block2 on Mac and the cluster CPU | 22 | 1 type .py; 2 type .sbatch |
| [2026-11-24_daily-report-timing](2026-11-24_daily-report-timing/) | research/(internal) (excerpt) | daily report 11-24: optimisations that changed compute allocation, performance line, H100 adaptive line | 1 | rest of the daily report (physics and other lines) |
| [2026-11-24_dmrg-opponents](2026-11-24_dmrg-opponents/) | research/(internal) | GPU DMRG vs ITensorMPS.jl, YASTN; grouped GEMM (v3g) timings | 50 | none |
| [2026-11-24_h100-adaptive](2026-11-24_h100-adaptive/) | research/(internal) | H100 adaptive closing rules: run times per rule | 35 | 4 type .sbatch |
| [2026-11-25_infinite](2026-11-25_infinite/) | research/(internal) | infinite-cylinder engine (VUMPS, excitations) vs TeNPy: time and memory | 100 | 1 no timing/memory field (physics data); 9 physics figure; 7 type .py |
| [2026-11-25_stage6_torus](2026-11-25_stage6_torus/) | research/(internal) (REPORT.md as excerpt) | GPU layer engine and SU(2) layer DMRG on tori vs block2: times, pool peaks, core hours | 67 | REPORT §0-5, §7, §9; geometry, calibration, published.json, bonds/, ed/ (physics); 1 no timing/memory field (physics data) |
| [2026-11-25_triplet-cert](2026-11-25_triplet-cert/) | research/(internal) (REPORT.md as excerpt) | certificate-line resource use; refactor 178 s -> 124 s | 75 | REPORT §1-10, 12-13, 15-33 (proofs, audits; audit run times of §22-25, §30, §33 stay there); code/, audit/, cert/, out/ outside out/ris; 1 no timing/memory field (physics data) |
| [2026-11-26_daily-report-timing](2026-11-26_daily-report-timing/) | research/(internal) (excerpt) | daily report 11-26: benchmark line (SU(2) projection, triplet source, two-layer solve, slab LUT) | 1 | rest of the daily report (engine line, physics, certification) |
| [2026-11-26_gpu3e-accept](2026-11-26_gpu3e-accept/) | research/(internal) | acceptance of gpu3p/gpu3e/gpu3ge (YC6 41 -> 31.7 s, YC8) | 151 | 1 checksum list; 1 type .gz; 1 type .patch; 4 type .py; 4 type .sbatch |
| [2026-11-26_lsm30](2026-11-26_lsm30/) | research/(internal) | 30-site all-block ED times (sub engine, H100 vs CPU) | 19 | 18 type .edc; 2 type .sbatch |
| [2026-11-26_su2-sym](2026-11-26_su2-sym/) | research/(internal) | SU(2)-native symmetry projection: 201 s vs U(1)-expansion route | 23 | none |
| [2026-11-26_triplet-source](2026-11-26_triplet-source/) | research/(internal) | triplet-source tool: read-archive vs solve-and-save times and GPU memory | 27 | none |
| [2026-11-26_yc8-joint-replay](2026-11-26_yc8-joint-replay/) | research/(internal) | YC8 two-level excitation joint replay 7606 -> 5560 s | 9 | 3 type .sbatch; 1 type .sha256 |
| [2026-11-26_yc8-lut-reuse](2026-11-26_yc8-lut-reuse/) | research/(internal) | YC8 slab LUT built on the GPU: table-build and full-run times | 34 | 3 type .sha256 |
| [2026-11-26_yc8-slab-lut](2026-11-26_yc8-slab-lut/) | research/(internal) | YC8 single-slab lookup table vs paired original (21.577 vs 39.202 s) | 23 | 1 type .sbatch; 1 type .sha256 |
| [2026-11-26_yc8-slab-split](2026-11-26_yc8-slab-split/) | research/(internal) | YC8 slab split timings against the traffic model | 27 | 1 type .py; 1 type .sbatch; 2 type .sha256 |
| [2026-11-26_yc8-two-card-seg](2026-11-26_yc8-two-card-seg/) | research/(internal) | YC8 excitation solve on two cards (5560 -> 4242 s), NCCL transport | 35 | 8 type .sbatch; 4 type .sha256 |
| [2026-11-27_daily-report-timing](2026-11-27_daily-report-timing/) | research/(internal) (excerpt) | daily report 11-27: benchmark line | 1 | rest of the daily report |
| [2026-11-29_antiunitary-real-ed](2026-11-29_antiunitary-real-ed/) | ed-compiler/results/2026-11-29_antiunitary-real-ed/ | antiunitary real representation for ED: CPU matched-cost timings, memory | 9 | 1 physics figure; 1 type .patch; 1 type .zip |

## Not imported

- Physics folders whose run times are only bookkeeping: research/(internal) 2026-11-22_kagome-plateaus, 2026-11-22_kagome-xxz, 2026-11-22_kagome-correlations, 2026-11-22_nlce (and summary/2026-11-22_nlce-look.md), 2026-11-23_kagome-ising-first-order, 2026-11-23_kagome-singlet-pairs, 2026-11-24_stage4, 2026-11-25_window, 2026-11-26_yc6_branches, 2026-11-28_probe_spectra, 2026-11-26_research-a12-a13-round3, pro-research/, research-outputs/, proof-audit/, and the analytic folders from 2026-11-28 on. BENCHMARK.md still cites their times at the original paths.
- 2026-11-26_A12.3de_ninesite_15cut: not run with ed-compiler.
- research/(internal) only the timing sections listed above; the engine-line sections (e.g. VUMPS 2.2 s -> 0.70 s in reports/2026-11-25.md) mix physics and stay in the reports.
- research/(internal) survey and tool proposals; its timings repeat 2026-11-26_su2-sym.
- ed-compiler/notes/decisions.md: the engine ledger, maintained in the repository.
- ed-compiler/results/2026-11-21_000000_first-night/ris/: identical to the files already in 2026-11-21_000000_first-night/ris/ here. ed-compiler/results/2026-11-23_kagome36-probes and 2026-11-23_kagome-ising-first-order: identical to the kagome gapped copies. ed-compiler/results/2026-11-29_project-selection: project proposal, no timing.
- ed-compiler/explore/kagome_inf/bench/: ladder ED reference spectra for validating the infinite engine; the seconds fields are incidental.
