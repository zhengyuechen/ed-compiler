Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/SOURCES.md (copied 2026-11-30; the original is not maintained here)

# Targeted novelty check and source boundaries

Check date: 2026-11-29. For the topic selected in this round, **an antiunitary real representation within the same complex symmetry sector and its sparse orbit implementation**, this document records the closest known work, what the repository already implements, and how this round differs. It only checks sources and reads code; it adds no new performance experiments.

## 1. How this round's result should be positioned

**Conclusion: this is a new implementation and combination of the known antiunitary real-representation method in this repository's global `SubEngine` path. It is not a new antiunitary theorem, and there is not enough evidence to call it an original ED algorithm or a new conclusion about physical phases.**

| Layer | Known or existing content | Statement this round can support |
|---|---|---|
| Finite-dimensional mathematics | If an antiunitary involution `Theta` satisfies `Theta^2=1` and commutes with a Hermitian `H`, one can choose an orthonormal basis fixed by `Theta` in which `H` is a real symmetric matrix | A self-contained derivation and a check of the applicability conditions of this known mechanism; it cannot be claimed as a new theorem |
| Spin-chain methods | The relation between reflection, `+k/-k`, semi-momentum and a real Hamiltonian has detailed derivations and program implementations | Using real arithmetic also at general momentum is not a first in this round |
| This repository's DMRG | `SiteKind` already turns each layer's `(m,k)` space into a real basis fixed by reflection times complex conjugation | One cannot say the repository has not used this idea before |
| This round's global ED | In the original `SubEngine` orbit coordinates, identify `Theta e_i=a_i e_{p(i)}` and feed it into the generated row kernel via one-orbit/two-orbit transforms | A global, sparse, same-sector implementation newly added to the repository; it does not extend the intra-layer dense transform directly into a dense transform over the full space |
| Observables and dynamics | A real Hamiltonian does not mean that all observables or arbitrary state coordinates are real; symmetric sources and spectral functions already have mature tools | It is verified that the state conversion preserves the relevant physical information; this does not support claiming that a complete cross-sector source compiler is done |

Here `K`/complex conjugation means entrywise complex conjugation in the computational basis; without explanation it cannot be equated with physical spin time reversal. The prototype requires a real spin Hamiltonian, a valid site involution, a compatible sector character, and `Theta^2=1`; it does not implement general fermion signs, `Theta^2=-1`, or the treatment of all antiunitary groups.

## 2. Closest original literature and official source code

### [S1] Sandvik: an explicit precedent for reflection and semi-momentum

Anders W. Sandvik, *Computational Studies of Quantum Spin Systems*, AIP Conf. Proc. **1297**, 135 (2010); the arXiv version was submitted in 2011.

- [Pinned arXiv v1](https://arxiv.org/abs/1101.3281v1)
- [Full text, §4.1.4 "Reflection symmetry and semi-momentum states"](https://arxiv.org/html/1101.3281v1)
- [DOI](https://doi.org/10.1063/1.3518900)

**Verified content:** §4.1.4 constructs semi-momentum states from cosine/sine combinations of `+k/-k` and then adds parity; it discusses normalisation of short orbits, repeated basis vectors and real matrix elements. The sine/cosine expansion alone enlarges the block, and splitting by parity brings it back to the corresponding block size. Hence "nonzero momentum can use real arithmetic through the reflection structure" already has a direct precedent. [S1]

**Difference in this round:** the public interface still labels the original single complex-character sector; the transformed physical basis vectors may be complex, but the Hamiltonian matrix is real; the implementation works through the existing orbit representatives, pairs and finite phase codes, and does not rebuild a chain-specific semi-momentum/parity basis. This difference in presentation and implementation does not constitute a new real-representation principle.

### [S2] QuSpin: real arithmetic at nonzero momentum in existing software

Phillip Weinberg and Marin Bukov, *QuSpin: a Python Package for Dynamics and Exact Diagonalisation of Quantum Many Body Systems part I: spin chains*, SciPost Phys. **2**, 003 (2017).

- [Pinned arXiv v4](https://arxiv.org/abs/1610.03042v4)
- [Full text](https://arxiv.org/html/1610.03042v4)
- [DOI](https://doi.org/10.21468/SciPostPhys.2.1.003)
- [Official `spin_basis_1d` documentation and source page](https://quspin.github.io/QuSpin/modules/quspin/basis/basis_1d/spin.html)
- [Verified `base_1d.py` source at a pinned commit](https://github.com/QuSpin/QuSpin/blob/5bf9e5b266e6d8b70e5cf5973c7c7d59d62e412f/src/quspin/basis/basis_1d/base_1d.py)

The QuSpin `master` commit queried this time is `5bf9e5b266e6d8b70e5cf5973c7c7d59d62e412f`; the source blob SHA above is `e75f647f15f389244c597a590f6381d469409197`, confirmed by reading it back at the pinned commit.

**Verified content:** §2.3 of the paper states explicitly that general momentum does not commute with parity and uses semi-momentum states that yield a real Hamiltonian; the official source dispatches `kblock+pblock` to the corresponding `t_p_op` and basis-construction path. It also distinguishes a real Hamiltonian from other operators with imaginary matrix elements. [S2]

**Difference in this round:** the prototype targets this repository's general finite site-permutation groups, one-dimensional little-group characters, optional spin flip and the global `SubEngine`; it does not add, for chains, a real basis that did not exist before. Not all QuSpin backends have been audited one by one, and no same-hardware, same-task performance comparison was made, so one cannot claim to be better than QuSpin or to have something QuSpin lacks.

### [S3] XDiag: orbit encoding and symmetric sources already have mature implementations

Alexander Wietek et al., *XDiag: Exact Diagonalization for Quantum Many-Body Systems*, SciPost Phys. Codebases **70** (2026).

- [Pinned arXiv v3](https://arxiv.org/abs/2505.02901v3)
- [Full text](https://arxiv.org/html/2505.02901v3)
- [DOI](https://doi.org/10.21468/SciPostPhysCodeb.70)
- [Official user guide: 11-symmetries](https://awietek.github.io/xdiag/user_guide/11-symmetries/)

**Verified content:** §5.1–5.2 of the paper describe real/complex coefficient dispatch, Lin tables, orbit-representative lookup and sublattice coding; §4.4 gives a Lanczos spectral-function example. The official symmetry guide explains group and character checks, symmetric blocks, and generating a source at a given momentum by group-averaging an operator over a representation. [S3]

**Difference in this round:** the focus of the work is feeding antiunitary orbit pairing into the existing generated `SubEngine` row body. Orbit encoding, sublattice tables, building a source by momentum and Lanczos spectral functions cannot be counted as inventions of this round. This time the full set of XDiag low-level backends was not audited; the same interface was not seen on the pages read, and this does not support asserting that XDiag contains no related implementation.

### [S4] ed-compiler main line: an intra-layer real representation already exists

Pinned main line: `dfb0d385a0c43285d2b82273e05339fa4558dbed`.

- [`edc_dmrg.py`](https://github.com/zhengyuechen/ed-compiler/blob/dfb0d385a0c43285d2b82273e05339fa4558dbed/edc_dmrg.py): `SiteKind.__init__`, `_realify`
- [`edc_dmrg_mirror.py`](https://github.com/zhengyuechen/ed-compiler/blob/dfb0d385a0c43285d2b82273e05339fa4558dbed/edc_dmrg_mirror.py)
- [`edc_sub.py`](https://github.com/zhengyuechen/ed-compiler/blob/dfb0d385a0c43285d2b82273e05339fa4558dbed/edc_sub.py): existing global orbit, index and generated-kernel path
- [`test_conjugate.py`](https://github.com/zhengyuechen/ed-compiler/blob/dfb0d385a0c43285d2b82273e05339fa4558dbed/test_conjugate.py): existing conjugate-sector reuse check

**Verified content:** `SiteKind` builds the matrix of reflection times complex conjugation on each `(m,k)` block, obtains `Ur` by dense linear algebra, and verifies that the intra-layer Hamiltonian is real; this layer-basis implementation explicitly limits the layer size. `edc_dmrg_mirror` already handles mirror phases on the basis of this real structure. There is also a reuse mechanism for isospectral conjugate sectors. [S4]

**Difference in this round:** the global ED does not create a dense transform matrix comparable in size to the full Hilbert space; it uses a monomial antiunitary action on orbits. Its goals are real vector storage for the same chosen sector, on-demand coordinate access and paired output; it is neither the first introduction of the antiunitary idea into this repository nor the same as simply skipping the other conjugate sector.

### [S5] Earlier research on automatic layout and joint execution

Pinned research branch: `55bd1a6c86a950c4a21c807cb8f16932bb4c12ca`.

- [Automatic layout report](https://github.com/zhengyuechen/ed-compiler/blob/55bd1a6c86a950c4a21c807cb8f16932bb4c12ca/research/automatic_layout/REPORT.md)
- [Joint execution report](https://github.com/zhengyuechen/ed-compiler/blob/55bd1a6c86a950c4a21c807cb8f16932bb4c12ca/research/joint_execution/REPORT.md)
- [This round's independent audit](audit_prior_planning.md)

That branch already has Burnside/cyclotomic dimension and work counts, layout search, CPU fusion, selection caches and virtual-rank communication counts. It provides no H100 measurement basis for this round; its main constraint is that resident Hv, number of solves, measurement cost and one-time workflow must be reported separately. This round cannot list these existing techniques as new results. [S5]

## 3. Scope of this check and conclusions not drawn

The targeted questions checked were, in order: whether general momentum already had a real ED method; whether existing projects actually implement it; whether this repository already uses reflection times complex conjugation; what exactly this round's global sparse path changes in interface and cost; whether observables/sources belong to existing methods.

What was actually read: the relevant sections of the original papers above, QuSpin's official one-dimensional basis dispatch source, XDiag's official symmetry guide, and the relevant files and reports of this repository at the pinned commits. This is not an exhaustive survey of all historical literature, code branches, non-public ED programs or implementations of general antiunitary groups.

Therefore this round may state:

> The existing antiunitary real structure is applied to ed-compiler's global `SubEngine`, giving a sparse orbit implementation that keeps the original complex character sector, a check of the applicability conditions, and independent small-system verification.

It may not state "first to make general-momentum ED real", "a new antiunitary symmetry", "first half-memory ED" or "an original real-basis algorithm", nor may it take a search with no hits as proof that nobody has implemented the same details before. Whether this reaches a stronger level of algorithmic novelty would require a more specific, comparable breakthrough in complexity or scope of applicability, and a more complete precedent check.

## 4. Explicit boundary for cross-sector sources and physical results

If a source maps the original sector into another sector, one must compute the matrix `B_out^dagger O B_in` and track the character, normalisation and possibly different real structures on each side. A real representation of `H` alone does not generate this map automatically. XDiag's representation-specific operators and spectral-function examples show that this research area already has mature precedents. [S3]

This round's independent chirality check assembles the three-body operator directly on a small system and verifies that the conversion loses neither purely imaginary matrices nor the expectation values/transition weights of general complex states. It is not a production three-body kernel, nor a completed cross-sector source compiler. Being able to recover the old complex coordinates is a compatibility feature and should not be passed off as a new response-function algorithm.

Likewise, the finite-size spectrum and observable consistency checks only show that the representation change preserves the chosen physical problem. They do not determine the infinite-system phase of kagome or any other model, nor do they prove any new gapped/gapless conclusion; the H100 time and whole-machine memory gains still need verification on the real target hardware.
