Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/REPORT.md (copied 2026-11-30; the original is not maintained here)

# ED compiler structural optimisation study: a sparse antiunitary real representation within the same complex momentum sector

Date: 2026-11-29. Research start: 01:59:26 America/New_York (06:59:26 UTC).
The user-given limit was six hours; this round delivered early after completing the closed loop described below. Research, validation and finalisation of the report ended at 2026-11-29 02:36:48 America/New_York, 0 h 37 min 22 s after the start; the subsequent upload/archive is counted separately. Source identity is given in HANDOFF.md and MANIFEST.json.

## Conclusion

This round implemented and validated a usable, explicitly selected CPU FP64 path: for complex-character symmetry sectors that satisfy the conditions, it uses \(A=P C\) to turn the orbit coordinates of global ED into real coordinates, and fuses this transformation into the existing Hamiltonian row generator. The complex dimension, momentum, full spectrum and degeneracies of the sector are all preserved; Hv constructs no full complex input or complex output buffer. For each antiunitary two-cycle only one row of the original Hamiltonian is computed.

**This is a new implementation and composition of known mathematics in this repository's global ED path, not a new antiunitary theorem, nor a proven first-of-its-kind ED algorithm.** The repository's own DMRG layer already has a related realification, and Sandvik and QuSpin already have real-arithmetic methods for nonzero momentum. The reviewable contribution of this round is the sparse orbit pairing, the phase-correct single-row fusion, the integration with the existing solver/replay/scan/CLI, and validation including failure cases and competing implementations.

The results also contain clear negative conclusions: the prototype did not become the fastest engine on all small systems; the existing stored-connectivity and layout paths are usually faster on the measured systems that fit in memory. Cold-compile and graph-construction costs swallow the gain on smaller tasks. H100, CUDA and multi-GPU were not run at all, so no GPU-speedup conclusion can be drawn from this round's CPU data.

The physics validation chose the finite-momentum spin response of the 18-site kagome. It tests low-lying levels within the same sector, spectral weight, total-spin selection rules, antiunitary-odd sources and resolvent residuals. The weight of one low-energy state is \(802.039761162645\) times weaker than the strongest line among the lowest 18 computed levels; both lowest states carry nonzero spectral weight, so no strict dark gap was found here, and no phase identification of the infinite system is made from it.

## 1. Read identity, existing implementation and research boundary

| Object | Actually read SHA |
|---|---|
| main | dfb0d385a0c43285d2b82273e05339fa4558dbed |
| research/joint-execution-planning | 55bd1a6c86a950c4a21c807cb8f16932bb4c12ca |
| Common ancestor of the two | 18e054fea7d784183d3ea4b6be416b715d298d8f |

At read time both remote heads matched the fixed commits provided by the user. The research branch has two follow-up commits of its own, but lacks the six follow-up commits of main: c4f819e, d26c330, e44f762, c1d7858, 846bb6b, dfb0d38. The main-line work it lacks includes the installation/CLI quick start, GPU layer DMRG, stored states/excited states, grouped products, mirror and Ritz combination, the contribution guide and the package check. Therefore this round created a local research branch on main and read the old reports independently, without replacing the main line with the old branch.

Read the main-line AGENTS.md, README, CHANGELOG, the relevant source, tests and recent commits; also read in full the old branch's automatic_layout/REPORT.md and joint_execution/REPORT.md. The full audit is in audit_main.md and audit_prior_planning.md.

### Actual call chain and where the costs are

With examples/kagome12.edc as the entry point:

1. edc_cli.parse/run constructs LatticeCluster and SpinHalfModel; group provides the site permutations and one-dimensional characters. The spin model stores real XXZ/exchange bonds and longitudinal fields, with fixed nup.
2. SubEngine selects top-level sites, reorders bits, builds subword minimum/stabilizer/permutation tables and combinatorial indices; representatives are mapped to compact row numbers via bitmap and rank.
3. edc_sub.source generates C/OpenMP or CUDA. Each hop calls the existing rep_of/index, keeping the character and stabilizer normalisation. The main-line row coefficient contains
   \[
   \frac{J_{xy}}2\,\chi(g)\sqrt{\frac{s_{r'}}{s_r}}.
   \]
4. matvec dispatches between on-demand generation and complete or partial stored connectivity. The separate LayoutEngine reuses structure through expansion, local pair operations and folding; its compact coordinate order differs from SubEngine's.
5. ground_energy calls the existing two-vector Lanczos; ground_state_vector reconstructs via replay or a kept basis, checks the true residual and repairs if needed. Paths with dimension at most 400 take the dense shortcut; all performance examples in this round are larger than 400.
6. measure S computes the static structure factor through the existing same-sector scalar/star-averaged operator. A general rectangular-source interface that is frequency-dependent or changes magnetisation and momentum is not yet in this main-line path.

The important costs of the on-demand path are the per-hop representative search, orbit phase/normalisation, and vector storage and reads/writes. Stored connectivity trades more space for eliminating the representative search; layout can further change intermediate tables and local operations. Hence "the original on-demand kernel got faster" is not equivalent to "the best existing engine got faster".

This round did not re-propose the repository's existing two-vector Lanczos, replay, SU(2) layer construction, conjugate-sector deduplication, reduced-basis scans, FTLM, static bond/chirality Gram analysis, GPU DMRG or stored-state/excited-state features. The earlier research also already has exact Burnside/cycle/root-of-unity counting, which must not be renamed as a new result.

The negative results of the earlier planning report also constrain this round's comparisons: the joint measured eight-run workflow took 3.2087090160002845 seconds, losing to the estimated 2.228933190999669 seconds; cache gain ranges overlap; layout and batching gains do not multiply; the virtual-rank payload is not a multi-GPU communication measurement. This round does not reuse those CPU numbers as GPU predictions.

## 2. Candidates and selection

The two candidates formally screened in this round are in CANDIDATES.md.

| Candidate | Mathematical mechanism and properties | Conditions, costs and failures | Actual integration path | Physics use |
|---|---|---|---|---|
| A, implemented in depth | \(A=P C\) preserves the character sector and \(A^2=1\); its action on orbits is phased one-/two-cycles; sparse real basis and single-row fusion | real H, suitable normalizer, complete phases/stabilizers; adds an \(O(d)\) map; no gain without a suitable P, with A²≠1, complex sources, all self-paired, or unfavourable memory access | SubEngine representatives/row → new accessor/output → original Lanczos/replay/operator/CLI | same-momentum low spectrum and finite-q response, reducing the corresponding Krylov coordinate storage |
| B, not implemented | directly compile \(P_\beta O P_\alpha\), with the target sector fixed by the representation of \(O\); a source Gram can eliminate strictly redundant columns | little group, magnetisation change, short orbits and fermionic signs must be complete; a full-rank source does not reduce work; darkness does not prove absence of low states in the spectrum | a new rectangular source between two existing bases, then call the target Hv | probe visibility for neutron/Raman/chirality etc., cross responses |

A was chosen because its equivalence loop is clear, it directly changes the global vector representation, and it can reuse the current row generator. B could extend the compiler's physics coverage but needs larger operator infrastructure. This round only used independent small-system code to construct the physical sources B would need; it did not describe this reference construction as a completed scalable source compiler.

## 3. Self-contained derivation

### 3.1 Orbits, stabilizers and sectors

Let the finite group \(G\) act on the computational spin basis by real permutation matrices \(U_g\), and let \(\chi\) be a one-dimensional unitary character. For an orbit representative \(r\), let
\[
s_r=|\operatorname{Stab}_G(r)|,\qquad
e_r=\frac1{\sqrt{|G|s_r}}\sum_{g\in G}\overline{\chi(g)}\,U_g|r\rangle.
\]
This vector is nonzero if and only if every stabilizer element \(h\) satisfies \(\chi(h)=1\). On allowed orbits its norm is one, and \(U_g e_r=\chi(g)e_r\). The \(s_r\) of distinct short orbits cannot be omitted.

Take a site permutation \(P\) satisfying
\[
P^2=1,\qquad PGP=G,\qquad
\chi(PgP)=\overline{\chi(g)}\quad(g\in G).
\tag{1}
\]
Let \(C\) be complex conjugation in the computational basis and \(A=PC\). Because \(P\) is a real permutation, \(A^2=1\); Eq. (1) guarantees that \(A\) preserves the original single-character sector.

It must also independently satisfy
\[
AHA^{-1}=H.
\tag{2}
\]
The prototype uses a sufficient condition: the parameters of H are real, and every bond/longitudinal field is strictly invariant under P; it also checks that H preserves the requested original group. The code checks exact equality of the actual floating-point coefficients and does not set tiny symmetry breaking to zero. This is a conservative condition: symmetric coefficients produced by some trigonometric operator factories that differ only in the last bit are rejected; fields or bonds that are equivalent only within the selected sector may also be rejected.

For translations, inversion maps \(T_R\) to \(T_{-R}\), so any momentum can satisfy the character condition. But if P commutes with some little-group element, that element's character must be real; complex point-group representations may need a mirror in place of inversion. \(C\) preserves magnetisation and flips the sign of \(S^y\); it **is not physical spin time reversal**. This round does not use it to claim that Kramers degeneracy is removed.

### 3.2 Fixing the phases

Let \(p(r)\) be the orbit representative of \(P r\), and choose a canonicalizing group element \(g_r\) such that
\[
U_{g_r}|Pr\rangle=|p(r)\rangle.
\]
Changing variables in the orbit sum and using Eq. (1) gives
\[
A e_r=a_r e_{p(r)},\qquad a_r=\overline{\chi(g_r)}.
\tag{3}
\]
P normalizes G, so the stabilizer orders at both ends are equal; the stabilizer character of an allowed orbit is one, so different valid canonicalizers give the same phase. From \(A^2=1\):
\[
p^2=1,\qquad |a_r|=1,\qquad a_{p(r)}=a_r.
\tag{4}
\]
The last equality is not a conjugate. Because the second application is antilinear, \(A^2e_r=\bar a_r a_{p(r)}e_r\).

The repository's rep_of returns the \(\chi(g_r)\) that sends the queried configuration to the representative; the new map must take its conjugate. Once a character is identified as a root of unity of finite order, an integer phase code is stored; when spin flip is −1 and the spatial root order is odd, the root order is extended to the least common multiple of the original order and 2. After the map is built, each entry is checked for the partner involution and equality of the phases at both ends.

The mathematical conclusion assumes the input really is a one-dimensional character of a finite group. The implementation follows the floating-point characters provided by lattice/group: the root-identification tolerance is 1e−11, the tolerance for verifying canonicalizer phases in the map against the identified root is 1e−9, and compatibility is then decided by integer root codes. This is not a symbolically exact proof for arbitrary floating-point input; the strict equivalence of Eqs. (1)–(9) must be understood separately from the rounding errors of the double-precision implementation.

### 3.3 A real basis of the same dimension

For a two-cycle \(j=p(i)>i\), define
\[
f_i=\frac{e_i+a_i e_j}{\sqrt2},\qquad
f_j=\frac{i(e_i-a_i e_j)}{\sqrt2}.
\tag{5}
\]
The two columns are orthonormal and A-invariant. The real coordinates \(u_i,u_j\) correspond to the original coordinates
\[
x_i=\frac{u_i+i u_j}{\sqrt2},\qquad
x_j=a_i\frac{u_i-i u_j}{\sqrt2}.
\tag{6}
\]
If \(p(i)=i\), take \(h_i^2=a_i\) and set \(f_i=h_i e_i,\;x_i=h_i u_i\).

Forming U from these columns,
\[
U^\dagger U=I,\qquad A U=U C,\qquad
H_R=U^\dagger H U=\overline{H_R}=H_R^T.
\tag{7}
\]
So this is a strictly equivalent change of representation. The original complex Hilbert space still has dimension d, and \(H_R\) is a real symmetric matrix of the same dimension d. \(k,-k\) are not merged, and no level, degenerate component or competing spin is dropped; each level can be given an A-invariant eigenbasis. An arbitrary complex superposition still needs complex coordinates, i.e. two real vectors.

### 3.4 Fused Hv

Whenever the original row generator needs \(x_\ell\), Eq. (6) or the fixed-point formula reconstructs only this complex scalar, without generating the full x. For a two-cycle, compute only
\[
y_i=(Hx)_i.
\]
By Eq. (2) and A-invariance of the input, \(y_j=a_i\bar y_i\), hence
\[
(H_Ru)_i=\sqrt2\,\Re y_i,\qquad
(H_Ru)_j=\sqrt2\,\Im y_i.
\tag{8}
\]
The fixed-point output is
\[
(H_Ru)_i=\Re(\bar h_i y_i).
\tag{9}
\]
Here the component outside the real part is mathematically zero, a consequence of Eq. (2), and must not be treated as an unverified approximation.

Each anchor owns its two output coordinates exclusively, so no atomic writes are needed inside CPU OpenMP. If f is the number of fixed points, the number of original rows strictly computed is
\[
\boxed{\frac{d+f}{2}}.
\]
This is not an unconditional two-fold speedup, nor does the number of canonicalizations drop by exactly this ratio for every system: different rows can have different numbers of allowed hops. In the extreme \(f=d\) the row count is not reduced.

### 3.5 Observables and the fermionic-sign boundary

If \(A O A^{-1}=\epsilon O\), \(\epsilon=\pm1\), then
\[
\overline{U^\dagger O U}=\epsilon\,U^\dagger O U.
\]
A-even operators are real and A-odd operators are purely imaginary; for Hermitian O the latter correspond to \(i\) times a real antisymmetric matrix. The expectation of an A-odd Hermitian operator in an A-invariant state is zero; for a general non-Hermitian A-odd operator the expectation is only guaranteed to be purely imaginary, e.g. \(O=iI\). A general complex superposition in a degenerate subspace need not remain A-invariant and can have a nonzero chiral expectation. Chirality and cross responses cannot be handled by "taking the real part".

The current operator API only compiles real SpinHalfModel operators that satisfy all the original symmetries and the A-even condition; odd operators were validated through an independent reference and explicit coordinate conversion, and there is no production three-body/chirality kernel yet. from_complex keeps general complex coordinates by default; only an explicit require_real checks and returns a real array; an odd source can first be multiplied by an overall i, but a mixed odd/even source must keep both parts and their relative phase.

For a fermionic Fock basis, the group action carries occupation-dependent signs. If
\[
U_P|r\rangle=\sigma_P(r)|Pr\rangle,\qquad
U_{g_r}|Pr\rangle=\sigma_{g_r}(Pr)|p(r)\rangle,
\]
then Eq. (3) should read
\[
a_r=\sigma_P(r)\sigma_{g_r}(Pr)\overline{\chi(g_r)},
\]
and the stabilizer condition becomes \(\chi(h)=\sigma_h(r)\). This round did not implement this Hubbard extension, and did not use spin tests as fermionic validation.

## 4. Implementation location and interface

| File | Change and role |
|---|---|
| edc_real.py | RealSubEngine, group/model condition checks, partner/phase map, real-coordinate conversion, fused-kernel extension, operator/retune/scan interfaces and memory accounting |
| edc_sub.py | source gains an optional real_form hook; reuses the same head/rows/tail, keeps all existing character and stabilizer factors; the original default path is unchanged |
| edc_cli.py | solve real_basis=auto or a specified point operation; allowed only for CPU/sub/real spin, supports solve/scans/existing measurements, rejects unsupported dispatch; ordinary sub/layout solves can explicitly pass the existing rtol |
| pyproject.toml | declares the new module, passes the package import check |
| test_real.py | actual CLI, Lanczos/replay beyond the dense shortcut, complete small-system sector scan, family scan and invalid-option checks |
| examples/kagome18_real.edc | runnable CLI example |
| README, CHANGELOG | explicit experimental status, usage, strict symmetry checks and unimplemented scope |

The prototype is CPU FP64 with on-demand connectivity. stored real, CUDA, batch and multi-GPU are explicitly rejected or not provided, and will not silently fall back to another path carrying a GPU-acceleration claim. Sectors whose character is already real use the old real engine directly by default, with no new map; if the user explicitly forces another antiunitary, the accounting still takes the original real vectors as baseline and does not manufacture savings.

The generated library uses existing global table pointers. The current instance is rebound before every new Hv/operator call; interleaved ordering of different engines/operators/retunes has been checked. The race when different Python threads bind the same generated library simultaneously is unresolved; this does not affect OpenMP within a single Hv, but thread-concurrency safety should not be claimed.

Minimal command:

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python edc_cli.py examples/kagome18_real.edc
~~~

The source is delivered as a reviewable local branch and implementation.patch. This round does not push or merge into main.

## 5. Cost: strict counts, model and measurement given separately

### Strict array counts

For the original complex128 sector, m vectors need \(16md\) bytes; new float64 vectors plus the map need
\[
(8m+b)d,\qquad
b=\operatorname{sizeof}(\mathrm{partner})+
\operatorname{sizeof}(\mathrm{phase})\in\{5,6,9,10\}.
\]
partner uses uint32 when d is below \(2^{32}\), otherwise uint64; phase is uint8 when the order does not exceed 256, otherwise uint16, supporting characters with identified order below 4096. Commonly \(b=5\):

| Named working set | Old bytes | New bytes | Exact net saving fraction |
|---|---:|---:|---:|
| Two iteration vectors plus the new map | \(32d\) | \(21d\) | \(11/32\) |
| Three vectors plus the new map | \(48d\) | \(29d\) | \(19/48\) |
| Two vectors, worst case b=10 | \(32d\) | \(26d\) | \(3/16\) |

These are not process peaks, nor a halving of the memory of the whole computation. The old basis tables are kept; the declared size of the root/half-root constants is \(32M\) bytes, with the actual compiler layout not counted; Python metadata, compiler peaks, input fixtures, operator closures etc. are counted separately. The existing replay needs three vectors and its check one more; a passed-in v0 is also kept by the original solver as the replay start. This round additionally recorded the RSS of the Python worker itself, did not capture the overall memory peak of compiler subprocesses, and avoids substituting "two vectors" for the whole-workflow peak.

### Preprocessing, time and communication model

The new preprocessing comprises group/character/Hamiltonian validation of the candidate P, an extra C compile, the canonicalizer and rank of \(P r\) for every representative, and the O(d) pairing check. With \(C_{\rm rep}\) the cost of one existing representative search, the map part is \(O(d C_{\rm rep})\), and the temporary construction checks run in blocks. The prototype still constructs the original SubEngine first, so the old compile is also paid; a relatively expensive cold start is an actual result.

The exact number of original rows in Hv is \((d+f)/2\), and each kept row still calls the old hop logic. Each original complex-vector read is replaced by one or two real-coordinate reads plus a pair/phase read; two real coordinates together are still 16 bytes, so the bandwidth of each gather cannot simply be halved. The byte volume of vector-level BLAS drops and the number of representative searches drops, but irregular access and map reads offset part of the gain.

A single CPU machine has no cross-device transfer or communication. This round implemented no distributed protocol; if two paired coordinates belong to different devices, gathers may increase. It cannot be inferred from the scalars becoming real alone that the multi-GPU payload halves.

For H100 only a conditional capacity prediction can be given. If B is the actually available bytes and T the other tables that must stay resident, budgeting only two iteration vectors:
\[
d_{\rm old}\le\left\lfloor\frac{B-T}{32}\right\rfloor,\qquad
d_{\rm new}\le\left\lfloor\frac{B-T}{16+b}\right\rfloor.
\]
The common b=5 corresponds to an ideal capacity ratio \(32/21\), the worst case b=10 to \(16/13\). Advertised capacity was not plugged in to claim that some large system already fits on an H100, because CUDA tables, expanded buffers, construction peaks and the replay working set have not been measured.

### Fair CPU measurement

The complete raw records and all exact floating-point times are in BENCHMARKS.md, benchmark_analysis.json and benchmarks/. The hardware is the actually available AMD EPYC 7763, pinned to CPU 0, OpenMP/BLAS single-threaded; NumPy 2.3.5, SciPy 1.17.0, Python 3.12.14. No GPU.

The four strategies are the original SubEngine on demand, the new RealSubEngine on demand, the original SubEngine stored, and the existing main-line LayoutEngine. Fixed conditions of the three models:

| Name | Periods | nup, k, irrep, flip | Hamiltonian | Dimension |
|---|---|---|---|---:|
| kagome18 | (3,0),(0,2) | 10; (2π/3,π); X0; 0 | J1=1,J2=0.2 | 7272 |
| square20 | (4,2),(−2,4) | 10; (π/5,3π/5); X0; +1 | J1=1,J2=0.4 | 4587 |
| kagome24 | (4,0),(0,2) | 12; (π/2,π); X0; +1 | J1=1,J2=0.2 | 84155 |

Every strategy uses the same physical initial state; the SubEngine and LayoutEngine coordinates were first explicitly transformed in an independent fixture and Hv was checked, rather than merely using the same RNG seed. FP64, tol=1e−12, rtol=1e−10, maxit=2000, stable=3, keep=False; the iteration cap was not reduced. Cold cache once each; warm cache three new processes per strategy, each building a new basis and then solving three identical starting states, with the order rotated to reduce ordering bias.

The workflow includes input reading, model construction, basis/compile/map, any necessary operator compile, solve, replay/true residual and the total-spin observable; the full process time including Python import and Hv diagnostics is recorded separately. Seven single-Hv diagnostics are kept separate from the production workflow; this round did no performance-search tuning and has no CPU/GPU transfer cost. The cross-engine validation of the fixture is an offline fairness check and is not counted as a production cost of the new algorithm. The CPU results were not spliced with seconds from an old report on another machine.

The common fixture stores three physical starting states; cold runs read the same three-column input but solve only the first column, with the read time recorded separately. What is measured here is one-/three-solve tasks for the prescribed input; the offline reference matrix and coordinate validation costs are not disguised as production initialisation costs.

The 48 independent process records are complete, comprising 120 solves. Taking kagome24 as an example, all seconds keep the raw floating-point output:

| Strategy | Cold-cache full workflow, one solve | Warm-cache workflow, one-solve median | Warm-cache workflow, three-solve median | Kept engine arrays plus two vectors, bytes |
|---|---:|---:|---:|---:|
| Original on-demand complex | 24.681188795992057 | 23.93538522500603 | 71.14069057800225 | 3547032 |
| New on-demand real | 20.13489767000283 | 16.958269467999344 | 49.23342341100215 | 2621327 |
| Original stored complex | 5.520751725991431 | 2.946213547998923 | 7.442278012000315 | 25994848 |
| Original layout complex | 4.550499956996646 | 4.626628783000342 | 12.08329488200252 | 16385651 |

The iteration counts for the three starting states are 108, 106 and 107, identical across the four strategies. The maximum reconstructed-energy difference of each strategy across starting states/repeats is 5.3290705182007514e−14, and the maximum true relative residual does not exceed 4.7290027958395945e−11. The new map has 987 fixed points, 42571 rows are actually computed, the original dimension is 84155; the new map is exactly 420775 bytes.

The warm-cache three-task improvement of new over original on demand is present in all three examples, but the cold-cost conclusion differs:

| Example | Original on-demand cold workflow | New on-demand cold workflow | Warm-cache three-task time ratio "original on demand / new on demand" |
|---|---:|---:|---:|
| kagome18 | 2.543142500013346 | 3.7009440249967156 | 1.3176880184520599 |
| square20 | 1.9069369299977552 | 2.9252278950007167 | 1.1990703624717192 |
| kagome24 | 24.681188795992057 | 20.13489767000283 | 1.4449673747876022 |

The iteration counts of the four strategies are also identical in the other two examples: kagome18 is 99, 94, 92; square20 is 60, 57, 59. The kagome24 three-task full-process medians including Python import, Hv diagnostics and exit are 72.16762400099833 for original on demand, 50.00885040799767 for new on demand, 7.648801709998224 for stored and 12.337540547996468 seconds for layout. The full-process measure does not change the ordering above.

The final detailed timing tables are generated by analyze_benchmarks.py from all completed records. The result: the new real representation gives a measurable gain in the comparison where both are on-demand generation, and the kept basis arrays plus two vectors are smaller; but stored/layout are faster on these examples that all fit in memory. Small systems lose on cold start, so the default engine is not changed. Three repeats only support observations about these specific workloads and give no general statistical confidence conclusion.

![Trade-off between CPU time and named working set](cpu_tradeoff.png)

## 6. Independent correctness, counterexamples and revisions

The independent reference directly enumerates fixed-Sz bitstrings, forming the raw spin Hamiltonian and the full group projector
\[
\Pi_\chi=|G|^{-1}\sum_g\bar\chi(g)U_g,
\]
and builds an independent reference basis from its eigenvalue-1 subspace. It does not reuse the new pair/phase algorithm; it only reads the original representative configurations and reordering to identify the compiler's coordinates.

Coverage includes general momenta of square12, flip 0/±, nontrivial little groups, XXZ plus uniform field, kagome9/12 complex rotation characters, short orbits, and the whole-block 75-dimensional degeneracy of the zero Hamiltonian. 9 positive cases and 5 negative cases pass; full results are saved in independent_validation.json.

| Independent check | Maximum recorded absolute error |
|---|---:|
| Random real-coordinate Hv vs independent projected matrix | 1.1990411630899137e−14 |
| Full small-system sector spectrum | 3.4638958368304884e−14 |
| Eigenpair residual in the original spin space | 2.863043025307176e−14 |
| Frobenius difference of energy-cluster projectors | 7.452076005371608e−12 |
| Total chiral transition weight between energy clusters | 7.541168210722926e−16 |
| Static S(Q) after converting back to original coordinates | 1.1102230246251565e−16 |

Unitarity, Hermiticity, accumulate, round-trip conversion of general complex states and degenerate-subspace projections were also checked, rather than comparing non-unique degenerate eigenvectors one by one. The suitable group average of the independent chirality operator
\[
\chi_{ijk}=\frac{i}{4}[P_{ij},P_{jk}]
\]
is a nonzero purely imaginary matrix in the real basis; in one case the Frobenius norm is 0.5877806658194126, and the expectation in a general complex superposition is 0.006339858252101795, preserved before and after conversion. This is a check of physical-information fidelity, not a claim of an implemented production three-body operator.

### Counterexamples that must be rejected

A seven-site periodic chain, nup=3, q=1, with the Heisenberg H plus
\[
0.37\sum_i S_i^zS_{i+1}^zS_{i+3}^z.
\]
This term is real and translation-invariant but breaks the selected inversion. pair/phase and unitarity still pass, yet \(\max|\Im(U^\dagger H U)|=0.18499999999999991\). Wrongly using single-row fusion produces an Hv error of 0.10608115516803877; directly taking the real part shifts the full spectrum by up to 0.010766650158809177. Therefore model condition (2) cannot be replaced by the orbit condition. The independent algebra script reproduces this directly from the raw spin matrix.

Within the compiler's supported scope there are also genuine counterexamples: an asymmetric diagonal exchange that preserves the requested translation group but breaks the candidate mirror is correctly rejected by the prototype; the complex kagome X1 character fails for R3 while a suitable S0 succeeds. A²=−1, not normalizing the selected group, silent truncation of general complex sources, and forcing a complex baseline onto an already-real block can none of them use this method's gain conclusions.

Adversarial checks also found and fixed two actual implementation problems:

- NumPy complex128 converted via float could drop the imaginary part with only a warning; complex couplings/fields are now explicitly rejected first.
- When the original sector was already real, explicitly specifying P set active=True; the memory baseline now follows base.real, avoiding counting old real vectors as complex vectors.

The final CLI entry-point test then exposed an independent stopping-condition problem: the old CLI passed only the energy tolerance to Lanczos, the example's reconstruction residual was 3.0430496339944237e−06, and the test failed. The revision lets ordinary sub/layout solves explicitly pass the rtol the solver already supported; the example specifies 1e−10, and the test requires the true residuals of both representations to be below 1e−8. The test threshold was not relaxed. Omitting rtol keeps the original behaviour. After the revision the CLI, the complete quick start and the five new entry-point tests all passed again; the fair performance benchmarks used rtol=1e−10 directly from the start and are unaffected by this CLI revision.

Supplementary tests cover M=3 combined with flip=−1 into M=6, different inversion centres, empty sectors, interleaving of different engines/operators/retunes, an invalid retune not changing H, rejection of non-contiguous/overlapping/FP32/complex inputs, and uint16 phase for a genuine order-299 character. The uint64 ABI was force-validated on tiny sectors, and no claim is made from this of having run a large system with \(d\ge2^{32}\). Final test commands and return codes are in VALIDATION.md.

## 7. Discriminating physics validation

Uses the 18-site, periods (3,0),(0,2), pure nearest-neighbour J=1 kagome spin-1/2 Hamiltonian. Note it differs from the J2=0.2 of the performance benchmarks; the two data sets serve separate purposes. The geometric bonds and the full fixed-Sz matrices are constructed independently: M=0 dimension 48620, M=1 is 43758, 36 bonds, coordination 4 per site.

The raw M=0 computation gives
\[
E_0=-8.048270773541205,\quad
\|H\psi_0-E_0\psi_0\|=2.0204086764194283\times10^{-14},
\]
\[
\langle S^2\rangle=1.1474288026793439\times10^{-28},
\qquad k_0=(0,\pi).
\]
The ground state was not wrongly set to Γ here.

Probe and phase conventions:
\[
O^+(q)=N^{-1/2}\sum_j e^{+iq\cdot r_j}S_j^+,\quad
b_q=O^+(q)|0\rangle,\quad k_{\rm target}=k_0+q.
\]
Positions include the kagome intra-cell offsets, and the group character is \(\exp(-ik\cdot a)\). The target uses the complete translation-only, flip=0 M=1 sector; competing states such as S=2 are not removed.

| q | Target k | d | Lowest excitation energy E−E0 | Lowest-state weight | Total source weight |
|---|---|---:|---:|---:|---:|
| (2π/3,0) | (2π/3,π) | 7272 | 0.3445238922707805 | 0.03332060447896253 | 0.1247846191619828 |
| (2π/3,π) | (2π/3,0) | 7314 | 0.2845671776423089 | 0.00006666108677987283 | 0.22651560029539353 |

For the second q the lowest state carries only 0.00029428916460032647 of the total source weight. The strongest line among the lowest 18 computed levels is at 0.7084160232550651 with weight 0.05346484211977156, 802.039761162645 times that of the lowest state. This distinguishes "the low-energy dispersion position" from "the position of the probe's strongest line". Both lowest states are visible, so this cannot be called a strict dark threshold.

![Spin-response weights of the lowest 18 levels and positions of all levels](physics_weights.png)

Inversion times C preserves this S+ source, so the target real-coordinate source is real; the M=+1 branch of \(S^y\) is \(S^+/(2i)\), whose source is purely imaginary, and the API correctly refuses to take it directly as a real source. After multiplying by i each spectral weight is 1/4 of that of S+. Both sources have \(\langle S^2\rangle\) equal to 2.0; the S=2 states in the target are kept and their transition weights are numerically zero, consistent with the vector-probe selection rule for a singlet ground state.

For both examples the maximum energy difference of the lowest 18 levels from the raw reference is 5.3290705182007514e−14; the maximum spectral-weight differences are 3.469446951953614e−16 and 2.1462866206523046e−14 respectively. The errors of random Hv against the independent raw reference are 2.9790409838967277e−15 and 2.6668472207145996e−15 respectively.

### Response accuracy cannot rely on agreement of two implementations alone

Fix the Lorentzian broadening \(\eta=0.08\) and the frequency grid \(0,0.01,\dots,4\). Let
\[
z=E_0+\omega+i\eta,\quad x_m\approx(z-H)^{-1}b,\quad
r_m=b-(z-H)x_m.
\]
By self-adjointness, \(\|(z-H)^{-1}\|\le1/\eta\), so
\[
\left|D(\omega)-D_m(\omega)\right|
\le\frac{\|b\|\|r_m\|}{\pi\eta},\qquad
D=-\pi^{-1}\Im\langle b,(z-H)^{-1}b\rangle.
\tag{10}
\]
This upper bound recomputes the residual directly from the projected matrix of the independent raw spin Hamiltonian, rather than only reading the last Lanczos term.

At 180 steps the Hv and lowest-18-level checks had already passed, but the broadened-spectrum difference reached 1.0804935797914528e−05 and the actual density error bound reached 0.008870251047964873, so it was rejected. At 600 steps the two implementations' spectral difference for the second q was only 1.2785494885036996e−11, but the residual bound was still 2.501779950087488e−05, larger than the preset 1e−7, so it was also rejected. The failure records are kept.

The final two responses use 600 and 1200 steps respectively; for the same q both implementations use the same number of steps, and neither broadening nor tolerance was relaxed. The maximum differences over the full grid are 2.373101715136272e−15 and 9.242606680004428e−15; at the six directly checked frequencies 0.1, 0.3, 0.7, 1, 2, 4, the maximum density error bounds are 2.5149200150435027e−09 and 5.941953517911645e−12.

The six-point residual control is not a uniform interval certificate over the continuous full frequency axis; floating-point evaluation is also not outward-rounded interval arithmetic. The whole 401-point grid additionally has comparisons between the two implementations and of truncation lengths. The reference response uses full reorthogonalisation and keeps the entire Lanczos basis, and must not be taken as a two-vector production memory benchmark.

The role of the new representation for this physics problem is to let finite-q sources and Hamiltonians of suitable antiunitary parity use real Krylov coordinates while keeping the observable spectral intensities and phases. 18 sites could already be solved with the old engine, so it cannot be said that this physics result depends on this improvement to exist; the necessity for larger systems holds only when vector memory becomes the limit and CUDA/rectangular sources are completed later.

## 8. Novelty and closest work

1. Sandvik, Computational Studies of Quantum Spin Systems, §4.1.4, especially Eqs. (142), (144), (149), (152): semi-momentum and parity can give real matrices corresponding to complex momentum blocks. Original: [arXiv:1101.3281](https://arxiv.org/html/1101.3281v1). This round instead chooses an A-invariant basis within the original single-k sector, keeping a sparse orbit map and fusing the existing rows; the mathematical structure is closely related, and no first claim to general-momentum real ED is made.
2. Weinberg, Bukov, QuSpin I, §2.3, and the official spin_basis_1d source already discuss/dispatch nonzero-momentum real semi-momentum: [paper](https://arxiv.org/abs/1610.03042), [official source documentation](https://quspin.github.io/QuSpin/modules/quspin/basis/basis_1d/spin.html). This round did not rule out performance or originality against its entire underlying C/Cython product kernels.
3. edc_dmrg.SiteKind on this repository's main already builds a reflection-conjugation real basis for layer spaces, and edc_rows also maintains the corresponding phases; this is the most direct internal precedent. The difference is that this round's global-ED map has only one/two nonzero entries per column, with no need for dense realification of large blocks.
4. XDiag already provides symmetry groups, representations and probes symmetrized by representation: [paper](https://arxiv.org/abs/2505.02901), [official symmetry documentation](https://awietek.github.io/xdiag/user_guide/11-symmetries/). So the representation selection rules and general response framework of candidate B cannot count as new theory either.

The full scope of the targeted search, fixed source versions and which kernels were not audited are in SOURCES.md. "No implementation with exactly the same name was found" is not used to prove that nobody has done it. The most reliable positioning of this round is: **a reusable compiler extension of known physical/mathematical structure, with measured trade-offs; no proven new general algorithm or new-phase conclusion.**

## 9. Routes ruled out and exact resume point

Practices ruled out as grounds for success in this round: directly dropping the complex part, ignoring short-orbit normalisation, judging A from real couplings alone, applying inversion to all complex little-group irreps, comparing only the lowest energy, reporting only Hv time, using the same seed in place of the same physical vector, ignoring the stored/layout competitors, substituting agreement of two response implementations for error control, calling a small-system full-space source a scalable compiler, and extrapolating CPU speedups to H100.

If continuing, the current first unimplemented step has two clear branches:

- **Hardware branch:** connect the scalar accessor and paired output of edc_real.source_extension to edc_sub's CUDA table binding and output partitioning, and first do a full cost and peak-memory comparison on a single H100 with the same model, same coordinates and same residual. It must be compared against the fastest currently applicable GPU engine, measuring map construction, host/device transfer, replay, fixed-row fraction and gather; no multi-GPU gain conclusion before these gates pass.
- **Physics-interface branch:** using the full-spin reference of physics_demo.fourier_raise as the oracle, implement a rectangular S+ operator directly between source/target orbits, keeping \(k_{\rm target}=k_{\rm source}+q\), both stabilizer normalisations and the A parity of the source. Until this step is done, this round's demo cannot be extrapolated into a one-click response tool for tens of sites.

There is no need to wait for these two follow-ups to use the completed CPU real kernel, but the current evidence supports keeping it as an explicitly selected low-storage path, not replacing the default strategy. Exact commands, current files, scope not run and resume checkpoints are in REPRODUCE.md and HANDOFF.md.
