# T and P measurements inside SU(2) multiplets

The production entry point is `edc_su2_sym.py` at the repository root: it takes the pickle written by `su2_far.py ladder save=`
and outputs the norm, T/P/PT, H/HT, the two kinds of T weights and projected energies, the four class weights and error estimates.
All MPS bonds and device matrix indices are always `(2j,k)` multiplets and are never converted to magnetic-quantum-number states.
Only the small CG coefficient tables and the single-layer physical basis use magnetic quantum numbers; GPU and CPU share the contraction code.

T shifts row `y` by `L/2`, with `x -> x-t` across the boundary; source layer `r` maps to target layer
`n-1-r`; P uses `lat.P[r]`; PT is T first, then P. Taking the highest/lowest m of every layer verifies that the
mapping does not depend on m; orthogonality (unitarity when complex) and unique label images are checked, and both symmetries and the
square identities are verified from the bond table with J. For c > 2 the in-layer translation is a phase in the layer momentum k and the layer map is a complex matrix
(the stored state tensors remain real, expectation values take the real part, and the imaginary part is output as a check). As a site
permutation PT = T1^m TP (m = 2 for 48 sites), so it commutes, and the four class weights are given, only in sectors with exp(2πi mK/c) = 1 and 2K ≡ 0 (mod c);
geometries that do not satisfy these conditions stop immediately.

Acceptance (2026-11-26, H100): 24 sites, 8 states, all 485 items against the U(1) tool and explicit full vectors pass
(largest difference ⟨HT⟩ 1.2e-13); 48 sites S=1 K=2 D=500/2000/3000 all pass against the archive;
at D=3000 a full round takes 201 s, with device in-use peak 5.73 GiB and pool reserved peak 5.77 GiB.

The saved vertex of every layer is uniformly `R[a,s,b]=<s ms;b mb|a ma>`, layer 0 included.
The total singlet Phi of the chain plus ghost is used, summing over the ghost magnetic quantum numbers on both sides.
In the formulas below j, S and x are ordinary spins; the code parameters are twice these. The gauge tensors of the backward zipper are

```
C0[b,c,g] = <b mb;c mc|S mg> / sqrt(2S+1)
C1_x[b,c,g,h] = sum_mx <b mb;c mc|x mx><x mx;1 h|S mg> / sqrt(2S+1)
```

The forward zipper uses `C_rank[b,c,h]=<b mb;rank h|c mc>/sqrt(2c+1)`, with no dangling
ghost index. All gauge tensors are Frobenius-orthonormal. Every step coefficient is obtained by first contracting the magnetic indices with explicit CG
and then projecting by solving the Gram equations; the largest element-wise residual must be `<1e-10`.
Open operators carry h; closed operators use `sum_h (-1)^h X_h Y_-h`.
G is the transpose of the transfer operator in the same gauge basis, contracted from the other end; hence E/G close at any cut.

H uses `SU2ModelFar.Hs` and `terms/meta` exactly: nearest-neighbour terms once, far terms once after matching
`dep` and `arr`; identical X objects share the opening step. H takes one step per layer, each nearest-neighbour term
two steps and each far term three; the accuracy re-check adds one, one and two steps respectively and changes the closing cut.
The HT delta is the sum over terms of the absolute differences between the two closing orders, plus the propagated normalised cut difference; this is a
numerical error estimate, not a rigorous error bound. T, P and the norm report the values at all cuts and their spread.
When a weight is below `max(1e-12,100*delta)` the program does not divide by the weight and reports `energy not resolvable`;
if the error of the energy numerator is too large, no energy is reported either. Reconstruction checks without a resolved energy are marked SKIP.

The GPU uses blocked GEMM (two matrix multiplications per pair, CG coefficients as scalars) and uploads the original
MPS only once. An allocator hook records the in-use/reserved byte peaks of the device pool after every allocation, and they are also sampled after block operations;
free pool blocks are released at every stage. The allocator statistics cover the CuPy pool; the 5-second nvidia-smi
sampling of the Slurm job also includes overheads such as the CUDA context. CG time is part of the environment/H time and must not be added twice.
Performance and numerical results hold only once they have been run on a GPU node; locally only `py_compile` is run.

## Check order

`check24` fixes four `(S2,K)` and `D=12,200`, keeping the `sweeps=6,extra=4` and the default seed of the old conversion check.
D=200 is the larger D under test; the program does not automatically take it as evidence of
convergence. Against the U(1) tool, an independent permutation of the physical sites and the explicit fixed-Sz Heisenberg
action, every quantity gets PASS/FAIL, and a failure shows the first difference immediately; in GPU mode the native CPU path is compared as well.
Only this check imports the U(1) conversion and gapcert. The optional `ed=/.../ed24.json` shows the nearest ED
level of the same kind; this is not a claim of proven convergence. `check48` does not import U(1) and compares only against the archive references.

Run from the repository root (replace the state file names with their actual absolute paths):

```bash
export TREE=$PWD
JOB=$TREE/explore/kagome_gap/torus/su2sym/su2sym.sbatch
CMD='check24 device=gpu out=check24.json' bash "$JOB"
# Submit the next two groups only after check24 has passed completely, and do not start them at the same time:
CMD='check48 refs.json /absolute/state_D500.pkl /absolute/state_D2000.pkl device=gpu out=check48-500-2000.json' bash "$JOB"
# After the previous group has passed, or all its differences have been explained:
CMD='check48 refs.json /absolute/state_D3000.pkl device=gpu out=check48-3000.json' bash "$JOB"
```

`TIME_LIMIT=4:00:00 CMD='...' bash "$JOB"` overrides the default of 2 hours.
Slurm's `#SBATCH` does not expand environment variables, so use the bash submission entry above, or
`sbatch --time=...` by hand. Output goes to the submission directory. By default the search for `edc_su2_sym.py` starts two levels
above the submission directory and goes up level by level; this directory is actually four levels below the repository root, so always exporting TREE explicitly is recommended.

In `refs.json`, numbers are best stored as strings to keep their significant digits; the example values come from the reference archive:

```json
{
  "500": {
    "w_plus": "0.4996009031205106",
    "E_plus": "-20.70524241927357",
    "E_minus": "-20.706122351858905",
    "HT": "0.016967112748221456",
    "T": "-0.000798193758978822"
  },
  "2000": {
    "T": "0.006455076811634142",
    "w_plus": "0.503228",
    "E_plus": "-20.81430428",
    "E_minus": "-20.81152563",
    "E": "-20.8129239229"
  },
  "3000": {
    "T": "0.008297410585078026",
    "P": "0.9999325884322641",
    "PT": "0.008297339255772104",
    "w_plus": "0.504149",
    "E_plus": "-20.82561527",
    "E_minus": "-20.82295335",
    "E": "-20.8242953570"
  }
}
```

The default tolerance is half a unit of the last given digit, so even a last-digit rounding difference of a full-precision archive
FAILs; tolerances are never silently loosened. If the archive has an approved uncertainty, write it explicitly as
`"T":{"value":"...","atol":"..."}`; the output records the actual tolerance and every difference.
T uses the sign of the physical translation; the raw mirror overlap of the old tool must not be taken as T.

Standalone measurement command:

```bash
CMD='measure /absolute/state.pkl out=su2sym.json device=gpu energy=1 ops=T,P' bash "$JOB"
```

Every named check in the JSON has pass/value/tolerance, including the difference between H and the saved E, and the weight and energy
reconstructions. Note that the E of the old save branch is the minimum over the closing history, while T belongs to the state of the last round; if the two
differ, the H check will FAIL, as it should; inspect the original record, and do not substitute the historical minimum for the expectation value of the state.

## Performance diagnostics and regression

`profile=1` records under `profile.pairs` in the JSON, per pair and per forward/backward
scalar/open/pass/close: call counts, matrix-multiplication counts, `2*m*n*k` floating-point operation counts (a complex multiplication counts
4 times), `out` write counts (including the first assignment), time, rate, the decimal order of magnitude of `m*n*k` and a histogram of the exact
`m x n x k` shapes. `repeated_shapes_per_step` is a histogram of the number of GEMMs with the same edge, channel and shape in each step
(including the transformation matrix multiplications; this is not evidence that they can be batched). Timings include Python,
allocator and counting overheads; `profile_sync=1` synchronises the device before and after each step and gives synchronised wall time rather than pure GPU
kernel time. The default unsynchronised times reflect only submission and host work and must not be read as device throughput.

`hamiltonian_cache` gives the cumulative device pool high-water marks before and after the call, the cache entries/hits and the bytes of retained tail
arrays; these cumulative high-water marks are not increments between two experiments. To compare the actual peak of the cache, run with
`cache=0` and `cache=1` separately on the same state and with otherwise identical parameters. The cache keeps tails until the Hamiltonian
call ends; forward close keeps them only until the current opening group ends; deferred reads also keep a few device
scalars. `deferred_reads=0` turns deferred reads off. `cut_check=value` does not compute the H/HT alternates
and delta, and does not report the projected energies, or pass the reconstruction checks, that need these error estimates. Batching is not implemented yet;
`batched=1` raises an explicit error; whether to add it will be decided once cluster profiles show that same-shape GEMMs can be batched.

Run `check_perf_host.py` on a compute node: it repeats the first 24-site D=12 case of check24,
loads the original implementation with `git show b7af4b0:edc_su2_sym.py` as a bit-exact baseline, compares the cache, deferred-read,
profile and value modes, and prints the profile table. The script performs numerical computation and is not meant to be run locally.
