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
       alt="Speed-up of ed-compiler over TeNPy (23x), ITensor CUDA (15x), XDiag (13.9x on chain 36, 3.2x on kagome 36), block2 SU(2) (13x triplet, 2.3x singlet on 8 cores, 1.6x on 64 cores), SciPy (8.9x) and a GPU FTLM code (6.8x), each on the same machine and problem">
</p>

## Highlights

- **1.6–23× faster on the same machine and the same problem.** It beats XDiag, SciPy, TeNPy, block2, ITensor (CUDA) and a published GPU finite-temperature Lanczos code, with equal or lower energies, and in most of these comparisons it also needs less memory (2–23× less; see the [comparison](#comparison-with-other-packages) for the cases where it needs more).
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

Measured on 7 December 2026 (main `3ca6403`); memory is the peak of the process (CPU) or of the card (GPU).

| Package | Problem | Machine | Theirs | ed-compiler | Speed-up | Memory |
|---|---|---|---|---|---|---|
| [XDiag](https://github.com/awietek/xdiag) 0.6 | ground state, same symmetry block: chain 36 / square 6×6 (on the fly) | 64-core Xeon Gold 6548Y+, 64 threads | 537 / 587 s, 43.9 GiB | 38.6 / 69.7 s, 47.0 GiB | 13.9 / 8.4× | 0.93× |
| XDiag 0.6 | ground state, kagome 36 Γ, space group: stored matrix / on the fly | same node | 146 / 825 s, 108 / 38 GiB | 45 / 343 s, 27 / 1.6 GiB | 3.2 / 2.4× | 4.0 / 23× |
| SciPy (`eigsh` on CSR) | ground state, 24-spin kagome cylinder, S_z = 0 | same node, one thread | 75.5 s, 4.0 GiB | 8.4 s, 0.41 GiB | 8.9× | 9.8× |
| [TeNPy](https://github.com/tenpy/tenpy) | DMRG to 10⁻⁸, same cylinder (χ = 1200; ours D = 600) | same node, 8 threads | 93.4 s, 0.94 GiB | 4.1 s, 0.42 GiB | 23× | 2.2× |
| [block2](https://github.com/block-hczhai/block2-preview), SU(2) | 60-spin kagome cylinder, SU(2) in both codes: singlet to 10⁻⁴ J / triplet to 5 × 10⁻⁴ J | 8 cores | 156 / 2232 s, 1.2 / 2.2 GiB | 68 / 170 s, 0.57 / 0.93 GiB | 2.3 / 13× | 2.2 / 2.4× |
| block2, SU(2) | same | 64 cores | 123 / 1310 s, 3.8 / 5.5 GiB | 78 / 142 s, 0.66 / 1.0 GiB | 1.6 / 9.2× | 5.7 / 5.4× |
| [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl), CUDA | DMRG D = 2400, 60-spin kagome cylinder; E = −26.6445035 (theirs) vs −26.6445478 (ours) | one H100 | 640 s, whole card | 42.4 s, 11 GiB | 15× | – |
| GPU FTLM of Ghassemi Tabrizi & Kühne | their benchmark (arXiv:2607.17429): kagome 36, 30 blocks, R = 8, 60 steps | one H100 | 1532 s, 30 GiB | 226 s, 65 GiB (527 s, 29 GiB without stored tables) | 6.8× | 0.46× |

**Basis setup.** XDiag takes 155–345 s to set up the basis of these blocks, ed-compiler 0.6–7.4 s.

**Published runs on other hardware.** Against the published numbers for the periodic Heisenberg chain:
- XDiag needs 7.60 s (36 sites) and 131 s (40 sites) per step on a 64-thread node.
- [lattice-symmetries](https://github.com/twesterhout/lattice-symmetries) needs 124.6 s per product (40 sites, 128 cores).
- One H100 takes 0.026 s, 1.03 s and 0.25 s for the same problems.

The hardware differs, so these rows measure time for the same problem, not the method alone.

**Where another code is the better choice.**
- **Device memory for FTLM.** With stored tables our finite-temperature Lanczos needs about twice the device memory of the GPU FTLM code above (65 against 30 GiB); computed on the fly it needs the same.
- **Many cores for SU(2) DMRG singlets.** Our SU(2) solve does not speed up beyond 8 threads; on a full 64-core node block2 is within 1.6× for singlets.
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
| [`src/edc/`](src/edc) | the library, the package `edc`: the compiler core (`import edc`), `edc.lattice`, `edc.ed` (exact diagonalisation), `edc.hubbard`, `edc.dmrg` (layer DMRG, CPU and GPU), `edc.umps` (infinite cylinders), and the command-line front end `edc.cli` |
| [`tests/`](tests) | correctness checks against exact values, dense diagonalization and independent references; `tests/data` holds their reference numbers |
| [`bench/`](bench/README.md) | benchmark and verification drivers organized by function (`ed/`, `dmrg/`, `ftlm/`, `spectra/`, `compare/`), recorded data (`data/`), and `bench/regression.py` |
| [`examples/`](examples) | model files for `edc` |
| [`explore/`](explore) | research drivers used by some modules: SU(2) × momentum ED (`su2ed`), SU(2) DMRG (`dmrg`), kagome tori and cylinders, infinite-cylinder references |
| [`gapcert/`](gapcert) | the gap certificates |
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
need CuPy and a CUDA device, and `test_sub_multi` needs two GPUs (four for its 4-card sets). The continuous-integration job runs the CPU tests.

## Citing

If ed-compiler is useful in your work, please cite it through [CITATION.cff](CITATION.cff); GitHub's "Cite this
repository" button gives BibTeX.

## License

MIT, see [LICENSE](LICENSE). `src/edc/vendor/libomp` is the LLVM OpenMP runtime under its own license
(`src/edc/vendor/libomp/LICENSE.TXT`).

## Contributing

[AGENTS.md](AGENTS.md) maps each entry point to its implementations and checks. [CHANGELOG.md](CHANGELOG.md) records
changes to behaviour and defaults.
