Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# Spectral weight of local probes on the 36-site kagome torus (2,2),(-2,4)

Text, definitions, commands and benchmark table: `summary/2026-11-22_kagome-application-example.md`, section
"Spectral weight of local probes above the ground state of 36 sites"; working note
`notes/2026-11-23_kagome36-probe-weights.md`.

| file | content |
|---|---|
| `geometry.json` | sites (sublattice, cell), nearest-neighbour bonds, triangles in anticlockwise order, translations as site permutations, the two momenta (k/π; (2, 0) is Γ) |
| `gs_G.json`, `gs_M.json` | ground state of the two sectors: energy, residual, number of states |
| `probes_G.json`, `probes_M_B2.json`, `probes_M_A1B1.json`, `probes_M_A2.json` | per probe: kind, pattern, total weight, all 400 Lanczos coefficients (`alphas`, `betas`), the 60 lowest poles |
| `benchmarks.json` | per probe: inputs, total weight, lowest level with weight, first level above 1 %, first maximum of the broadened spectrum, cumulative shares, the first 60 Lanczos coefficients |
| `summary.json`, `summary.txt` | the table as printed by `bench/probe_post.py` |
| `fig_probes.png` | spectral functions, Gaussian width 0.012 |
| `logs/` | outputs of the cluster jobs (one H100 each), including the two timing runs of the layout engine |

Check without a GPU: `python test_probe_benchmarks.py` (benchmark numbers from the stored coefficients) and
`python test_probe.py` (the driver against explicit operators on 12 sites).
The record of kind M A2 (`probes_M_A2.json`) is the reference for probes that map one symmetry block into another.
