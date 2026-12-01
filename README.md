# ed-compiler

**Exact diagonalization, finite-temperature Lanczos and DMRG for quantum lattice models, compiled for the model and the machine.**

[![tests](https://github.com/zhengyuechen/ed-compiler/actions/workflows/tests.yml/badge.svg)](https://github.com/zhengyuechen/ed-compiler/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.9%2B-blue.svg)

ed-compiler treats a lattice Hamiltonian as a program to compile.

1. **Bonds.** It groups the bonds into a few families. Each family acts as one shift-and-mask operation on the bit string of a basis state.
2. **Symmetry.** It builds the symmetry group of the cluster: translations, point group, spin flip, and total spin where that pays.
3. **Code.** It generates C/OpenMP or CUDA code specialised to that model and sector, compiles it at run time, and runs Lanczos, finite-temperature Lanczos or DMRG on it.

A model is a few lines of text, and the same file runs on a laptop CPU or on an NVIDIA H100.

<p align="center">
  <img src="docs/figures/speedups.svg" width="860"
       alt="Speed-up of ed-compiler over TeNPy (20.8x), XDiag (14.4x), SciPy (13.1x), ITensor CUDA (11.4x), a GPU FTLM code (6.8x) and block2 SU(2) (1.2x on one core, 0.7x on 8 cores), each on the same machine and problem">
</p>

## Highlights

- **7–24× faster on the same machine and the same problem.** It beats XDiag, SciPy, TeNPy, ITensor (CUDA) and a published GPU finite-temperature Lanczos code, with equal ground-state energies. The one case where another code wins, block2 on eight cores, is in the [comparison](#comparison-with-other-packages).
- **Large symmetry blocks on one GPU.**
  - A 6.4 × 10⁹-state block (periodic chain, 42 sites) runs in single precision on one H100.
  - A kagome 36 product costs 0.41 ns per basis state.
  - The 2018 run of the 48-site kagome lattice cost 3.1 ns per state on 10,240 CPU cores.
- **SU(2) and lattice momentum in one exact-diagonalization basis** ([`explore/su2ed`](explore/su2ed)).
  - The basis: each kagome sublattice carries spin multiplets labelled by momentum, and the three sublattices are coupled to total spin S. Products are real grouped matrix multiplications.
  - Result: in the singlet sector of the 36-site kagome torus at Γ (3.98 × 10⁷ coefficients), the Lanczos run takes 93 s on one H100. Its ground state, −15.781555118991, agrees with S_z diagonalization to 10⁻¹².
  - Exact-diagonalization codes usually combine S_z with the lattice symmetries, or use SU(2) on chains and small clusters. Here both enter together on a two-dimensional torus.
- **Several GPUs of one node.**
  - S_z exact diagonalization: each product does two bulk transposes, and the work scales 3.65–3.84× on 4 H100s while the memory per card drops to a quarter.
  - SU(2) × momentum product on 4 cards: 2.9–3.2×.
  - Independent symmetry sectors in parallel: 2.05× on 2 cards.
- **DMRG for two-dimensional cylinders and tori on the GPU.**
  - Whole layers of spins are DMRG sites; products are grouped cuBLAS calls.
  - Saved states, further states of one sector, and an SU(2) layer DMRG.
  - Uniform MPS and plane-wave excitations on infinite cylinders.
- **Thermodynamics, spectra and certificates.**
  - Finite-temperature Lanczos over every symmetry block, in a field.
  - Dynamical structure factors.
  - Two-sided bounds on the singlet–triplet gap that never build a state vector ([`gapcert/`](gapcert)).

## Comparison with other packages

Every row is one problem, run on one machine by both codes. The two codes reach the same energy, except where the
row gives both energies.

| Package | Problem | Machine | Their time | ed-compiler | Speed-up |
|---|---|---|---|---|---|
| [XDiag](https://github.com/awietek/xdiag) 0.6 | one Lanczos step, same symmetry block: chain 36 / square 6×6 / triangular 36 / kagome 36 | 64-core Xeon Gold 6548Y+, 64 threads | 5.43 / 15.2 / 2.81 / 4.18 s | 0.635 / 1.567 / 0.115 / 0.291 s | 8.6 / 9.7 / 24 / 14× |
| SciPy (`eigsh` on CSR) | ground state, 24-spin kagome cylinder, S_z = 0 | same node, one thread | 75.7 s | 5.8 s | 13× |
| [TeNPy](https://github.com/tenpy/tenpy) | DMRG to 10⁻⁸, same cylinder (χ = 1200; ours D = 600) | same node, 8 threads | 95.9 s | 4.6 s | 21× |
| [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl), CUDA | DMRG D = 2400, 60-spin kagome cylinder; E = −26.6445035 (theirs) vs −26.6445478 (ours) | one H100 | 646 s | 56.6 s | 11× |
| GPU FTLM of Ghassemi Tabrizi & Kühne | their benchmark (arXiv:2607.17429): kagome 36, 30 blocks, R = 8, 60 steps | one H100 | 1616 s | 236 s (508 s without stored tables) | 6.8× |
| [block2](https://github.com/block-hczhai/block2-preview), SU(2) | singlet of the 60-spin kagome cylinder to 10⁻⁴ J, SU(2) in both codes | one core / 8 cores | 113 / 173 s | 93 / 254 s | 1.2 / 0.68× |

**Basis setup.** For the two 36-site 2D clusters, XDiag takes 258–652 s to set up the basis and ed-compiler 2.6–3.9 s.

**Published runs on other hardware.** Against the published numbers for the periodic Heisenberg chain:
- XDiag needs 7.60 s (36 sites) and 131 s (40 sites) per step on a 64-thread node.
- [lattice-symmetries](https://github.com/twesterhout/lattice-symmetries) needs 124.6 s per product (40 sites, 128 cores).
- One H100 takes 0.026 s, 1.03 s and 0.25 s for the same problems.

The hardware differs, so these rows measure time for the same problem, not the method alone.

**Where another code is the better choice.**
- **Multi-core CPU singlets.** block2 parallelises its block loop over all cores, while ours is single-threaded Python. For SU(2) singlets on a multi-core CPU, block2 is faster.
- **The largest clusters.** The record sizes (48–50 spins: Wietek & Läuchli 2018, Läuchli et al. 2019, Nakano & Sakai 2022) need terabytes per vector. They run on CPU supercomputers with distributed memory. ed-compiler works within one node; its multi-GPU paths are new.
- **Broad model coverage.** QuSpin, XDiag, HΦ, ITensor and TeNPy cover many more models (bosons, multi-orbital fermions, generic operators) and have larger user communities.

Problem sizes, versions, energies and the scripts that reproduce each row are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md); every individual measurement is in [benchmarks/](benchmarks/BENCHMARK.md).

## Quick start

Requirements: Python 3.9 or later and a C compiler with OpenMP.
- **macOS:** clang from the Command Line Tools (`xcode-select --install`). The OpenMP runtime comes with this package.
- **Linux:** gcc.

```bash
git clone https://github.com/zhengyuechen/ed-compiler
```

```bash
python -m pip install -e ./ed-compiler
```

This installs the modules and the command `edc`. A model is a few lines of text:

```bash
cat > kagome12.edc <<'EOF'
lattice kagome a1=2,0 a2=0,2
couplings J1=1
sector Sz=0 k=0,0 irrep=X2 flip=+1
solve device=cpu
EOF
```

```bash
edc kagome12.edc
```

It prints one JSON line. The first run compiles the kernel (6 s on an Apple M2 Pro). Later runs take the compiled
kernel from `~/.cache/edc` (0.3 s):

```json
{"lattice": "kagome", "N": 12, "model": "heisenberg", "device": "cpu", "engine": "sub", "nup": 6, "k_over_pi": [0.0, 0.0], "irrep": "X2", "flip": 1, "dim": 10, "E": -5.4448752169718535, "iterations": 10, "seconds": 0.23}
```

| | |
|---|---|
| Lattice | kagome, 12 sites: 2 × 2 unit cells of 3 sites |
| Boundary | periodic in both directions: a torus with periods 2 a1 and 2 a2 (a1, a2 at 60°) |
| Hamiltonian | H = J1 Σ S_i · S_j over the 24 nearest-neighbour bonds, spin 1/2, J1 = 1 |
| Sector | S_z = 0, momentum (0, 0), irrep X2 (−1 under the sixfold rotation, +1 under the mirror S0), even under spin flip: 10 states |
| Reference | E0 = −5.444 875 216 — Läuchli, Sudan, Sørensen, PRB 83, 212401 (2011), Table 1, N = 12 |

A dense diagonalization of the 924 states with S_z = 0, written without any of this code, gives the same number to
10⁻¹⁰ (`tests/test_quickstart.py`).

Replace the sector line with `sector Sz=0 all` to solve every symmetry block of S_z = 0. `edc --help` prints the model
language, and [`examples/`](examples) holds more models: square J1–J2, parameter scans, Hubbard, DMRG on cylinders.

For the GPU engines, install the GPU extra on a CUDA 12 system: `python -m pip install -e './ed-compiler[gpu]'`.

## What it computes

| | |
|---|---|
| Models | spin 1/2 with exchange, Ising and field terms on any bonds (Heisenberg, XXZ, J1–J2–J3, …); Fermi–Hubbard |
| Lattices | chain, square (any periodic vectors, tilted included), triangular, honeycomb, kagome; tori and cylinders; any bond list |
| Symmetries | S_z; translations at any momentum; point groups with every one-dimensional irrep of the little group; spin flip; real forms of complex blocks; SU(2) in kagome ED and in DMRG |
| Exact diagonalization | Lanczos with stored, on-the-fly and layout engines; double or single precision; one or several GPUs; all blocks of a sector; parameter families in one pass |
| Finite temperature | finite-temperature Lanczos over every S_z sector and symmetry block: specific heat, entropy, susceptibility, magnetization in a field |
| Spectra and observables | structure factors, dynamical structure factor, probe-started spectra, correlations of ground states |
| DMRG | layers of spins as sites on cylinders and tori, CPU and GPU; saved and excited states; SU(2) layer DMRG; uniform MPS and plane-wave excitations on infinite cylinders |
| Certificates | two-sided bounds on the singlet–triplet gap of kagome tori without state vectors |
| Hardware | CPUs through C/OpenMP (macOS, Linux); NVIDIA GPUs through CuPy and CUDA 12 |

## Repository

| Path | Content |
|---|---|
| [`src/`](src) | the library: one module per engine (`edc.py`, `edc_sub.py`, `edc_glayout.py`, `edc_dmrg*.py`, …) and the command-line front end `edc_cli.py` |
| [`tests/`](tests) | correctness checks against exact values, dense diagonalization and independent references; `tests/data` holds their reference numbers |
| [`bench/`](bench) | benchmark drivers (ed-compiler, XDiag, QuSpin, ITensor, TeNPy, block2), figure scripts and `bench/regression.py` |
| [`examples/`](examples) | model files for `edc` |
| [`explore/`](explore) | research drivers used by some modules: SU(2) × momentum ED (`su2ed`), SU(2) DMRG (`dmrg`), kagome tori and cylinders, infinite-cylinder references |
| [`gapcert/`](gapcert) | the gap certificates |
| [`research/`](research) | reports and raw measurements of the automatic layout and execution selection |
| [`benchmarks/`](benchmarks) | every measurement behind the numbers on this page: [BENCHMARK.md](benchmarks/BENCHMARK.md) indexes the reports and the raw records |
| [`docs/`](docs) | [guide](docs/GUIDE.md), [benchmarks](docs/BENCHMARKS.md), [engine versions](docs/VERSIONS.md) |

## Tests

```bash
python tests/test_quickstart.py
```

```bash
python bench/regression.py out.json --quick
```

`bench/regression.py` runs every test script in its own process and writes a table and a JSON file. The GPU tests
need CuPy and a CUDA device, and `test_sub_multi` needs four GPUs. The continuous-integration job runs the CPU tests.

## Citing

If ed-compiler is useful in your work, please cite it through [CITATION.cff](CITATION.cff); GitHub's "Cite this
repository" button gives BibTeX.

## License

MIT, see [LICENSE](LICENSE). `src/edc_vendor/libomp` is the LLVM OpenMP runtime under its own license
(`src/edc_vendor/libomp/LICENSE.TXT`).

## Contributing

[AGENTS.md](AGENTS.md) maps each entry point to its implementations and checks. [CHANGELOG.md](CHANGELOG.md) records
changes to behaviour and defaults.
