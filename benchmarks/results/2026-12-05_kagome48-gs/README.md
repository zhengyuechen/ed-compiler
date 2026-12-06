# Kagome 48 ground state on one node of four H100 (2026-12-05)

Spin-1/2 nearest-neighbour Heisenberg model on the 48-site kagome torus (4,0),(0,4), sector Gamma, total spin 0,
trivial irrep of the point group (order 12).  su2ed on four H100 80GB HBM3 of one node (NVLink), FP64, main `c2de286`,
chunks 8x4x4, pipelined exchange; driver `explore/su2ed/tflops/run_48gs.py`.

| | |
|---|---|
| ground-state energy | E0 = -21.057787063468908 J (E0/N = -0.438703897156) |
| published value | -21.057 787 063 (Laeuchli, Sudan and Moessner, Phys. Rev. B 100, 155142 (2019), appendix table) |
| stored numbers per vector | 7,972,039,301 (63.8 GB in FP64; the momentum sector has 80,619,516,930 SU(2) coefficients) |
| set-up | basis 76.7 s, construction 254.0 s (host 204.7, layouts 5.0, plans 44.3) |
| product | 28.7-29.1 s (median 28.82 s) = 0.824 Pflop, 28.7 TF/s on four cards |
| Lanczos | 174 steps, 5016 s; stopped when the lowest Ritz value changed by less than 1e-12 between steps |
| wall time | 1 h 36 min for the job, about 6.4 H100-hours |
| memory per card | 53.2-55.7 GB in use (budget 52.7 GB), 69-72 GB reserved by the memory pool, 66.6-71.2 GB nvidia-smi peak |

At the stop the Ritz value still fell by about 1e-12 per step at a ratio of about 0.83, so the remaining error is
about 5e-12 J.  `gs48_gamma_s0.json` holds every alpha, beta and Ritz value, the step times and the set-up record.

Where the product time goes (sums over the 384 steps of one product): GEMM 41.7 card-seconds (10.4 s per card on
average, per-card work max/mean 1.48 from the dry plan), the exchange thread busy 18.0 s with packing, in-node copies
and adds, and 10.6 s waiting for GEMMs.  The cards are NVLink-connected, so the 18 s is the orchestration of many
small copies per step rather than link bandwidth; fewer, larger copies per step and work assigned by flops are the
next steps for this sector.
