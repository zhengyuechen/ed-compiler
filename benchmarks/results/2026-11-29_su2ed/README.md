# SU(2) × momentum ED (su2ed): method, verification, scale, novelty and new physics

Date 2026-11-29 (New York time). Code: ed-compiler branch `su2-ed` (8f174b6), integration branch `integrate-1129` .
Status: the kagome singlet and triplet sectors are verified on the GPU; point-group reduction, four-part coupling and intra-part bonds are not yet implemented.
Sections 5 and 6 rest on two rounds of literature checks (sub-agents; each entry notes whether the full text or the abstract was read).

## 1. Conclusions

- **Algorithm:** on the kagome lattice, SU(2) total spin and all translations can be used together in one basis.
  - Translations are diagonal; no recoupling is needed.
  - The action of the Hamiltonian becomes a set of dense matrix multiplications.
  - All coefficients can be taken real.
- **Verification:** on 12 to 36 sites, energies and gaps agree digit by digit with known values (Section 3).
- **Scale:** the kagome 36 singlet sector has only about $4\times10^7$ real coefficients per momentum; on one H100, one multiply takes 0.29 s.
  - kagome 48 with momentum reduction only has $8.1\times10^{10}$ coefficients; with point-group reduction added, about $6.7\times10^{9}$ (54 GB in double precision).
- **Fair comparison:** with the same spatial symmetry, the singlet sector is smaller than the $S_z=0$ sector by a factor $N/2+1$. With spin flip added, on 48 sites it is 12.5× smaller, and the triplet sector 8.7× smaller.
  - Published kagome 48 ($S_z$ basis): Wietek & Läuchli 2018 have blocks of $8.4\times10^{10}$, computed on 10,240 CPU cores; Läuchli et al. 2019 have sectors up to $5\times10^{11}$, using only part of the point group and the spin-flip parity.
  - So the value of this method lies not in the number of sites but in three things: exact total-spin resolution, the full $(S,\mathbf K,\text{point-group irrep})$ labels, and a cost lower by one to two orders of magnitude (one GPU vs a supercomputer).
- **Verified:** in this basis the point group acts as real orthogonal matrices and commutes with $H$ (Section 2.4).

## 2. Method

### 2.1 Problem and existing approaches

- **Model and difficulty:** the Hilbert space of the Heisenberg model $H=\sum_{\langle ij\rangle}J\,\mathbf S_i\cdot\mathbf S_j$ has dimension $2^N$. ED (exact diagonalization) must cut it into small blocks using symmetries:
  - $S_z$ conservation;
  - translation (momentum $\mathbf K$);
  - point group;
  - spin flip.
- **The S_z-basis approach:** basis vectors are $S_z$ product states. Each site permutation maps a product state to another product state, so symmetrization needs only "representative + phase".
- **Why SU(2) is hard:** eigenstates of the total spin $\mathbf S^2$ are superpositions of product states, and a site permutation turns one coupling scheme into another.
  - A general total-spin basis (coupling trees, Young tableaux) needs recoupling coefficients under translation, at a cost growing as the square of the dimension (Heitmann & Schnack 2019, 24-site ring).
  - So large-scale ED has so far used only $S_z$. Läuchli, Sudan, Moessner 2019 state explicitly that full SU(2) and the space group cannot yet be used together.
- **How much it saves:** looking at the spin part only, the singlet sector is smaller than the $S_z=0$ sector by about a factor $N/2+1$ (at $N=48$, 25×), and the triplet sector by about 8×.

### 2.2 Partitioning

- **Partitioning:** kagome has three sublattices. Treat each sublattice as a block, called a "part", with $n=N/3$ sites per part. Two facts:
  - every translation maps each part to itself;
  - every nearest-neighbour bond connects two different parts.
- **Basis within a part:** the $2^n$ states of each part are grouped by total spin into multiplets $|S,M,\alpha\rangle$.
  - $\alpha$ is chosen as a momentum eigenstate of that part: the translation group within a part is an abelian group of $n$ elements acting on the multiplicity space.
- **Total state:** the three parts are coupled to total spin $S_{\rm tot}$; the intermediate quantum number $S_{12}$ labels the coupling tree $((S_1S_2)S_{12},S_3)$:

$$
|\Psi\rangle=\sum X\big[S_1k_1\alpha_1,\;S_2k_2\alpha_2,\;S_3k_3\alpha_3;\;S_{12}\big]\;
\big|((S_1\alpha_1,S_2\alpha_2)S_{12},S_3\alpha_3)\,S_{\rm tot},M\big\rangle ,
\qquad k_1+k_2+k_3=\mathbf K .
$$

- **Why translation is diagonal:** translation acts only on $\alpha$ (multiplying by the phase $e^{i k_a\cdot t}$) and does not touch how the spins are coupled. So the total momentum is just the sum of the three part momenta, and no recoupling is needed. This is exactly what avoids the difficulty of the Heitmann–Schnack scheme.
- **Structure of the vector:** a set of dense three-dimensional arrays (blocks), each labelled by $(S_1,k_1,S_2,k_2,S_3,k_3,S_{12})$.

### 2.3 Action of the Hamiltonian

- **Matrix element of one bond:** the bond $\mathbf S_i\cdot\mathbf S_j$ ($i$ in part $a$, $j$ in part $b$) is the scalar product of two rank-1 tensors. By the Wigner–Eckart theorem, the matrix element equals
  - a coupling coefficient $W$ that depends only on the spin quantum numbers (6j type, computed exactly by numerics, valid for any $S_{\rm tot}$);
  - times the reduced matrices $\langle S\alpha\|\mathbf s\|S'\alpha'\rangle$ on the two parts.
- **Summing over momentum transfer:** the bonds between the same pair of parts are summed over the momentum transfer $q$:

$$
H\,X=\sum_{(a,b)}\sum_{q}\,c_{ab}(q)\,W\;\big(A_q\otimes A_{-q}\big)X ,
\qquad c_{ab}(q)=\sum_{\langle ij\rangle\in(a,b)}J\,e^{iq\cdot(\mathbf r_i-\mathbf r_j)} ,
$$

  where $A_q$ is the block of the reduced matrix of $\mathbf s$ on site 0 that maps momentum $k$ to $k+q$.
- **Computational form:** each term is "multiply each of the two indices of a block by a dense matrix", i.e. two GEMMs.

### 2.4 Everything real

- **Real part basis:** the part basis is chosen with the antiunitary operator $\Theta=K\cdot I$ (complex conjugation × site inversion within the part), such that $\Theta|\alpha\rangle=|\alpha\rangle$. $\Theta$ is compatible with $S^\pm,S^z$ and with translations, so the reduced matrices $A$ are real.
- **Real coefficients:** the phase of the part momentum states is taken as $\varphi_a(k)=-k\cdot\boldsymbol\delta_a$ ($\boldsymbol\delta_a$ is the sublattice offset). kagome bonds between two sublattices always come in $\pm\mathbf d$ pairs, so the coefficient becomes $c_{ab}(q)=2J\cos(q\cdot\mathbf d)$, also real.
- **Result:** the Hamiltonian is a real symmetric matrix in this basis. Memory is halved, and floating-point operations are about 1/4 of the complex case.
- **Corollary (verified):** complex conjugation of the coefficients is equivalent to the lattice $C_2$ times time reversal. It commutes with the whole $C_{6v}$, so the point group acts as real orthogonal matrices in this basis.
  - Check: on kagome 12 (all 12 point-group operations) and 18b, for S=0 and S=1 and every momentum, permutation operators built by brute force were projected onto the coupled basis.
  - Result: for every operation in the little group, $\rho_g$ has imaginary part $\le 2.5\times10^{-15}$, orthogonality error $\le 7.5\times10^{-15}$, $[\rho_g,H]\le 6.7\times10^{-15}$.
  - So point-group reduction can be done entirely in real arithmetic.

### 2.5 GPU implementation

- **Batched multiplication:** all GEMMs are planned in advance (pointer tables, shapes, coefficients); each step uses one call of `cublasGemmGroupedBatchedEx` (real double precision; cuBLAS does not support complex types).
- **Avoiding write conflicts:** the GEMMs within one batched call run in parallel, so GEMMs writing to the same output block must go into different batches ("colouring"). The first version missed this and gave wrong results.
- **Transpose:** one transpose kernel per pair of parts puts those two parts on the first and last axes of the tensor.
- **Lanczos:** eigenvalues only; Krylov vectors are not stored.

## 3. Verification

Torus naming follows Läuchli, Sudan, Sørensen 2011 (PRB 83, 212401): the 36-site kagome (12 unit cells) can be closed periodically in several ways, labelled 36a–d.
The two period vectors of **36d** are (2,2), (−2,4) in this code's lattice coordinates, of equal length at a 60° angle, so the cluster keeps the full hexagonal symmetry $C_{6v}$.
Since Leung & Elser 1993 it has been the most commonly used 36-site cluster, $E_0/N=-0.43837653$. In the figure below, a is the cluster (dashed lines are periodic boundaries) and b its 12 momenta:
1 at Γ, 2 at K, 3 at M, and the remaining 6 labelled Q.

![36d cluster](cluster_36d.png)

| Test | Result | Job |
|---|---|---|
| kagome 12, all coupled states built by brute force | basis orthogonal to $10^{-15}$; $H$ agrees to $10^{-15}$; 132 singlet and 297 triplet levels agree with $S_z$ ED ($2.8\times10^{-12}$, $9\times10^{-13}$) | 4741438 |
| kagome 18b | lowest 8 singlets and 8 triplets agree ($\le 8\times10^{-13}$); gap 0.284567178 (known 0.284567178) | 4741438 |
| GPU product = prototype | 12, 18b, 24, S=0, 1: $\le 10^{-15}$ | 4741458 |
| kagome 24, all momenta | $E_0=-10.589965547014$, gap 0.207828742 (known 0.207828742) | 4741465 |
| kagome 30, all momenta | $E_0=-13.154318948468$ ($S_z$ ED: −13.154318948470, ground state not at Γ), gap 0.152855536 (known 0.1528555364) | 4741466 |
| kagome 36d, Γ | $E_0=-15.781555118991$ (known −15.781555118990687) | 4741458 |
| kagome 36a, Γ | −15.787874847561 (known −15.787874847) | 4741468 |
| kagome 36b, Γ | −15.806927756107 (known −15.806927756) | 4741469 |
| kagome 36c, Γ | −15.814334002942 (known −15.814334002) | 4741470 |
| 36a all momenta | gap 0.144945554 (known 0.144945554) | 4741468 |
| 36b all momenta | gap 0.170275671 (known 0.170275671) | 4741469 |
| 36c all momenta | gap 0.184874846 (known 0.184874846) | 4741470 |
| 36d all momenta | gap 0.164189902 (known 0.164189902); lowest triplet at K=(π,0) (M point) | 4741467 |

## 4. Scale and resources

Measured on one H100 (momentum reduction only, point group not used):

| System | Sector | Coefficients | One multiply | Lanczos |
|---|---|---|---|---|
| kagome 24 | S=0, Γ | 26,122 | 6.4 ms | 106 steps, 0.9 s |
| kagome 30 | S=1, Γ | 2,566,926 | 0.12 s | 283 steps, 34 s |
| kagome 36d | S=0, Γ | 39,815,544 (0.30 GiB) | 0.29 s | 317 steps, 93 s |
| kagome 36d | S=1, Γ | 107,457,768 (0.80 GiB) | 1.23 s | — |

- One current bottleneck is plan generation in Python: the 36d triplet takes 379 s; it needs vectorization.

**Estimate:** SU(2) plus the full space group (momentum × point group), vectors in real double precision.

| System | Group order | $S_z=0$ sector | Singlet | Triplet | Singlet vector |
|---|---|---|---|---|---|
| kagome 48 (4×4) | 192 | $8.4\times10^{10}$ | $6.7\times10^{9}$ | $1.9\times10^{10}$ | 54 GB |
| triangular 48 | 576 | $2.8\times10^{10}$ | $2.2\times10^{9}$ | $6.2\times10^{9}$ | 18 GB |
| pyrochlore 48 | 288 (point group to be checked) | $5.6\times10^{10}$ | $4.5\times10^{9}$ | $1.2\times10^{10}$ | 36 GB |
| square 50 | 200 | $3.2\times10^{11}$ | $2.4\times10^{10}$ | $6.8\times10^{10}$ | 195 GB |
| triangular 52 (6,2) | 312 | $8.0\times10^{11}$ | $5.9\times10^{10}$ | $1.6\times10^{11}$ | 471 GB |

- For lattices with a one-atom unit cell (Bravais), such as triangular and square, the parts after partitioning are invariant only under a translation subgroup; the remaining translations exchange parts and are handled like the point group (part permutations).
- Pyrochlore has 4 parts, and a 2×2 partition of the square lattice also gives 4 parts; these need four-part coupling trees (several coupling paths) and intra-part bond terms.

## 5. Novelty

Reading marks: **full** = read the full text, **sec** = read the relevant sections, **abs** = read only the abstract or a secondary source.

### 5.1 Overall verdict

- **The combination is new:** every single ingredient has precedents. But we found no ED on a two- or three-dimensional periodic lattice that uses full SU(2) and all translations together, for any N, let alone the full space group.
- **Innovation we can claim:** parts are translation orbits (sublattices), and the multiplets within a part are chosen as part-momentum eigenstates. Then all translations are diagonal, the total momentum is just the sum of the part momenta, and neither group Clebsch–Gordan coefficients nor recoupling are needed.
- **What we cannot claim:** larger site counts.

### 5.2 Item-by-item conclusions

| Ingredient | Conclusion | Precedent |
|---|---|---|
| Sublattices as parts, momentum eigenstates within a part, diagonal translations | **Partly known** | Wietek & Läuchli 2018 (PRE 98, 033309, sec): kagome partitioned into three sublattices, used only for $S_z$ representative lookup. Bostrem, Ovchinnikov, Sinitsyn 2006/2010 (sec): point-group orbits as parts, SU(2) × group-irrep multiplets, 6j × group CG coupling, open clusters N ≤ 18. Our Fourier spin operators are the translation-group version of their double tensors. **Translation orbits as parts, used on periodic two-/three-dimensional clusters: no precedent found** |
| One-dimensional "translation subgroup + part exchange" | Known | Heitmann & Schnack 2019 (PRB 99, 134405, full): $N=2^n$ rings first couple the odd and even sublattices; a one-step translation exchanges the two parts and is only a phase on the coupling tree. But the part basis is not a momentum eigenbasis; momentum states still rely on projection plus orthogonalization; largest N=24, block 27,275 |
| Choosing a coupling tree compatible with the symmetry so that permutations produce only phases | Known | Waldmann 2000 (PRB 61, 6138, full): molecular rings N ≤ 8; he explicitly avoids the translation group because its irreps are complex |
| Real-basis trick | Principle known | Wigner's antiunitary argument; Sandvik lecture notes (2010, sec) build real semi-momentum states with reflections; Heitmann–Schnack avoid complex numbers with $D_N$. Our "complex conjugation × inversion within a part" also keeps momentum diagonal, which counts as technical novelty |
| Point group as part permutations | Ingredients known (Wietek–Läuchli 2018, Waldmann, Heitmann–Schnack, Bostrem) | Not yet implemented by us; cannot be written up as a result now |
| GEMM/GPU implementation of multiplet-basis ED | Not seen in ED | SU(2) DMRG on GPUs commonly uses the same pattern (Menczer et al. JCTC 2024, DGX-H100 about 0.25 PFLOPS, abs); an engineering transfer |
| Multiplet × momentum block structure | Already present in tensor networks | Hubig PhD thesis (LMU 2017, Section 5.3): hybrid-space DMRG with U(1)×SU(2)×Z_W; QSpace (Weichselbaum 2012, sec). The difference: in ours a whole spin sublattice carries one many-body momentum, without the fermion-only restriction of "one momentum per orbital" |

### 5.3 Evidence that "nobody has done SU(2) ED in two dimensions"

- Those stating explicitly "not done or not possible":
  - Läuchli, Sudan, Moessner 2019 (full);
  - Weiße 2013 (sec);
  - Nataf et al. 2016 (sec): SU(N) symmetry at the cost of spatial symmetry;
  - Wang, Zhang, Sandvik 2022 (sec): "no partitioning by total spin S".
- Flocke & Karwowski 1997 (full) call adding lattice symmetries to an S-adapted basis "formidable and unsolved".
- Total spin only, no spatial symmetry: Gozel & Nataf 2026 (arXiv:2610.15162, sec), Young-tableau ED, N=28, dimension $1.37\times10^{10}$, CPU MPI.
- Bernu et al. 1994 (sec): triangular 36 with $S_z$ plus the space group, resolving spin by $S^2$ projection; vectors still of $S_z$ size.
- Not checked: the MAGPACK full text (requires passing a CAPTCHA, not handled); theses from the Schnack and Läuchli groups.

## 6. New physics: candidate directions

| Rank | Target | Best existing result | What we can add | Scale (per irrep) | Engineering still needed |
|---|---|---|---|---|---|
| 1 | **kagome 48 (and 42b): full $(S,\mathbf K,D_6\ \text{irrep})$ spectrum** | Läuchli et al. 2019 (full): spin resolved only by flip parity; point group only $\{R_\pi,\sigma\}$; only the lowest level converged per sector; Σ, Λ sectors with odd S missing. Spin gap 0.168217 (at M); lowest triplet at Γ 0.17505 (twofold degenerate); singlet gap 0.021217; number of singlets counted only on 36 | Exact S-resolved gaps covering every momentum and every irrep; number of singlets below the triplet on 48. Can be compared directly with the monopole quantum-number predictions of the Dirac spin liquid (QED3) (triplet at Γ-E2, singlet at M; Sun et al. arXiv:2611.05174, sec), and with neural-network-state results (Raikos et al. arXiv:2611.18840, Γ only, extrapolated to about 0, DMRG gives 0.13(1)) | Singlet $6.7\times10^9$ (54 GB); triplet $1.9\times10^{10}$ (149 GB) | Point-group reduction; memory-saving layout; vectorized plan generation; triplet needs multiple GPUs or FP32 |
| 2 | **Shastry–Sutherland, N=44–48** | Lanczos up to N=36 (Wang, Zhang, Sandvik 2022); ED up to N=40 (Maity et al. 2025, sec) | New sizes, exact S; the question is spin-liquid window vs deconfined/first-order transition | about $10^{10}$ (estimate) | Four-part coupling; concrete clusters and bond assignment not checked |
| 3 | Triangular J1–J2, 48 | Wietek, Capponi, Läuchli PRX 2024: only one point, J2=0.125, about 2500×10^4 CPU core-hours | J2 scan with true S | $2.2\times10^9$ | Subgroup variant (parts invariant only under √3×√3 translations); intra-part J2 terms |
| 4 | Square J1–J2, 48/50 | ED up to N=40 (2010); 48 and 50 only at J2=0 | Spectrum near J2≈0.5 | $2.4\times10^{10}$ (50) | Same as above; the point group of these two clusters is only $D_2$ |
| 5 | Pyrochlore | Periodic ED up to N=32 (Astrakhantsev et al. PRX 2021; Pohle et al. 2023) | — | 48 sites cannot form a cubic cluster; 64 sites about $7\times10^{13}$, not feasible | Not recommended |
| 6 | kagome 48 finite-temperature Lanczos | Full-sector FTLM currently up to kagome 42 | SU(2) reduces the total work 8.7× | Largest sector S=3 about $2.9\times10^{10}$ | Very heavy |

**Note:** Wietek, Capponi, Läuchli 2024 point out that the two sizes 36 and 48 cannot separate 1/L from exponential decay. So 48 results can give a "fingerprint" (quantum numbers, degeneracies, level structure) but cannot by themselves decide whether there is a gap.

## 6b. Using physical structure to further reduce computation and GPU memory: measurements

the author asked on 2026-11-29: can physical insight be turned into features of the method that significantly reduce operation count or GPU memory? Candidate approaches are in the table below; the first three were measured first.

| Idea | Premise | Measurement | Conclusion |
|---|---|---|---|
| Point-group reduction (exact) | The point group is real in this basis | Section 2.4: holds fully on kagome 12, 18b | **Usable**, on kagome 48 about 12× |
| Hidden symmetry beyond the space group (exact) | Automorphism group of the bond graph larger than the space group | 42a (4,−2),(1,3): 28 = 28; 42b (2,3),(−4,1): 28 = 28; 48 (4,0),(0,4): 192 = 192; 36d: 144 = 144 | These clusters have **no** hidden symmetry (seen before only on 18b, 24, 24c) |
| Per-block ED selection, per-block precision allocation, sublattice-spin windows (approximation or precision allocation) | Ground-state weight concentrated on a few blocks | 36d singlet ground state | **Does not hold** for kagome (see below) |

Distribution of the 36d singlet ground state over the block basis:

- **By coefficient:** keeping $1-10^{-2}$ of the weight needs 63% of the coefficients; $1-10^{-4}$ needs 90%; $1-10^{-6}$ needs 96%.
- **By whole block:** keeping $1-10^{-2}$ needs 99.5% of the coefficients.
- **Energy after truncation:** keeping only the heaviest 50% of the coefficients gives weight 0.41, $\langle H\rangle-E_0=5.1\,J$.
- **By sublattice spin:** the weight is roughly proportional to the dimension of each $(S_1,S_2,S_3)$ combination, slightly favouring larger sublattice spins. For example (1,2,3) has 9.9% of the weight and 15.8% of the dimension; (2,3,4) has 7.5% of the weight and 2.9% of the dimension.
- **By momentum combination:** the weights of the 31 combinations lie between 3.8% and 5.0%, almost uniform.

**Interpretation:**
- The kagome ground state has no sublattice order, so it spreads almost uniformly in the "sublattice multiplet × momentum" basis; truncation by block or precision allocation saves little.
- Ordered states are the opposite (120° order on the triangular lattice, Néel order on the square lattice): tower-of-states physics means the weight concentrates on blocks with large sublattice spin and small multiplicity, where such truncation may be very effective. To be measured once the method supports triangular and square lattices.
- The distribution itself can serve as a diagnostic: whether the ground state has sublattice order.

For kagome, the remaining gains come from engineering:
- point group (about 12×);
- removing the transpose buffer (memory about 2–3×);
- single-precision storage with double-precision summation (about 2×);
- vectorized plan generation.

## 8. For the author to decide: physics target

ed-compiler choices need no written reason, but you need to choose.

- **(a) Do the full kagome 48 spectrum first (recommended).**
  - Serves the main-line gapped/gapless question directly, and best shows the value of this method: exact S and full space-group labels.
  - Cost:
    - point-group reduction and the memory-saving layout, estimated at a few days of engineering;
    - singlet about 1 H100 or H200; triplet needs a 4-GPU node or FP32;
    - compute estimated at about 30 s per multiply (about $10^{15}$ floating-point operations).
  - The result is fingerprint-level evidence, not a final verdict.
- **(b) Do Shastry–Sutherland 44–48 first.**
  - New sizes, and the question itself is hot.
  - But four-part coupling must come first, and the clusters are not yet checked; unrelated to the kagome main line.
- **(c) Both:** first (a), then (b) once four-part coupling works.

## 7. Reproduction

- Code: `explore/su2ed/`
  - `su2ed_proto.py`: prototype (numpy, loop over blocks, used as correctness reference);
  - `su2ed_gpu.py`: GPU engine;
  - `grouped_gemm.py`: ctypes wrapper for cuBLAS grouped GEMM;
  - `test_proto.py`: comparison with brute-force construction;
  - `run_gpu.py`: three modes check / energy / scan;
  - `check_pg.py`: point-group realness check.
- Running on the cluster: `cd edc/code_su2ed/explore/su2ed && ../../../venv/bin/python run_gpu.py scan 2 2 -2 4 36d`. The sbatch files of the individual jobs are in `edc/su2ed_*.sbatch`.
- Source of known values: the `KNOWN` table in `gapcert/twist_torus.py` (Läuchli 2011 tori).
- Literature: the papers read in the two rounds of checks (PDFs and extracted text) are in this directory under `refs/round1/`, `refs/round2/`.
