# YC8 single-card slab split timing

The baseline is `5af17cc1792877f845d859ab1a8fd117a79f8940`; the acceptance driver comes from the independent copy used by the earlier acceptance runs. The new `1slabsplit` still executes the original nine-stage operations of the single-slab engine, and each stage uses timestamps that the original timer already takes. Two kernels build the left and right slabs, and the third kernel adds the local Hamiltonian action to the right result. The three parts are recorded as `slab_sl`, `slab_sr` and `slab_hr`.

## Running

Unpack the archive into a separate scratch directory of your own, and run the following commands inside the unpacked `yc8_slab_split/`.

```bash
sha256sum -c SHA256SUMS
bash submit.sh
```

The submit script first looks for jobs of the same name with `squeue --me`. The Slurm entry uses 1 H100 and 4 CPU cores, copies the historical `gpu3e_accept/clean` into this job's directory, verifies the hashes of six key engine files, and then runs one cold and one warm independent process. Both are YC8, 56 spins, nup=28, K=0, D=2400, seed=0. The whole job only reads the historical baseline; results go to `runs/<jobid>/`. Submit from a scratch directory that stays accessible. The historical baseline must stay readable.

## Reading the results

- `warm.json` stores, on the same basis as the driver, the full-round seconds, pool peak in GiB, energy, true residual and number of products. `slab_split[]` is aggregated by actual sweep pass and layer number; each `visits[]` entry stores the size of that local solve, the operator-table length, the call count and the nine stage times in seconds. The two passes over a layer can have different sizes.
- `reslog` keeps the original content. `slab_split[].sweep` is numbered from 1 to 11; `visits[].engine_sweep` is the counter that the old driver and the engine increment together. The summary is taken as a snapshot before the extra products for the final true residual are computed.
- `assessment.json` compares with the complete warm JSON of the archived reference run, checking the per-pass energies, product counts, the full-precision true residual, the 3716 products, the cumulative slab time window and the sum of the three parts. The archived final true residual is 2.411459343062181e-6. The cold run warms up the file cache; the stage judgements use warm.
- `eligible_for_lookup_experiment` is true only when these checks pass, the left and right build times of layers 2, 4 and 6 together exceed 80% of the total slab time, and the per-output time of each of the six layer/direction combinations is at least 1.5 times the traffic model. The per-output time is weighted by the actual number of output elements of each call. The copy bandwidth of each layer is taken from `copy_out` of the same layer; 2.8 reads per output is a model assumption. Passing the threshold means that a lookup table is worth trying; the actual contribution of index decoding must still be measured by an H100 comparison before and after the change on the same trajectory.

## Local verification performed

15-spin YC6, D=48, nup=8, K=0: in the repository's NumPy emulation of the GPU backend, the baseline and the split driver complete the same schedule. 11 sweeps, 55 local solves, 495 products. Per-pass energies, product counts and the final true residual are identical. In every pass the sum of the three parts (left slab, right slab, local Hamiltonian) matches the original slab timing within 1e-6 s. The upstream `bench/dmrg_gpu/check_shared_slab.py 2 3 48 0 0` was run as well. The H100 acceptance is pending.

In an environment with the project's CPU toolchain installed, the small case can be reproduced from an independent snapshot.

```bash
export EDC_TREE=/path/to/clean-5af17cc
export PYTHONPATH="$PWD:$EDC_TREE/bench/dmrg_gpu/fakecupy:$EDC_TREE"
export EDC_CACHE="$PWD/.check_cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 EDC_DMRG_THREADS=1
python check_split.py
```

## Optional lookup-table version (LUT, H100 acceptance 2026-11-26)

Adds `1slablut` / `1slablutsplit`; the existing names, defaults, top-level engine files and the move kernel are unchanged.
`sl_build_lut` / `sr_build_lut` build a row and column index table once per Product according to the plan, and then locate outputs with a tile table of 256 contiguous outputs per block.
Output threads therefore need no binary search over labels, no variable 64-bit division, no NT scan and no binary search over column segments; the e order, conditions and arithmetic of the CSR accumulation are kept as they were.
Entries without a match still explicitly write 0.0. The left and right slabs still share the same memory. The nine-stage timing reuses the original observer through inheritance, without separately written stage operations.
This is a candidate awaiting H100 validation; neither a speed-up nor bit-identical results may be assumed in advance.

The left table stores per row int32 `(t,is)` and an int64 source row base, and per column int32 `(sp,b)`; the right table stores per row int32 `(sp,a)`,
and per column int32 `(t,js,b,Djs)` and an int64 source label base. A tile stores four int64: output base, row-table index, column-table index and effective width.
The extra device bytes are
`32*T_L + 16*ΣWL + 8*ΣC + 32*T_R + 8*ΣR + 24*ΣWR`, where
`T_L=Σ WL[i]*ceil(C[i]/256)`, `T_R=Σ R[j]*ceil(WR[j]/256)`.
A side that does not exist is not allocated; a side that exists but is empty writes zeros with one dummy tile/row/column (the actual byte count is as recorded).
`Product.lut_bytes`, the `lut_bytes` of split visits and `lut_table_peak_bytes` of the summary report the actual numbers;
the existing CuPy pool peak naturally includes these allocations, and they are not added again. The tables are rebuilt for every Product and not cached across solves.
On the host the only Python loop runs over labels / NT terms; rows, columns, bases and tiles are built in bulk with NumPy;
host table-building time is accumulated separately in `eng.prof['lut_build']`, not mixed into upload / slab, while device transfers are still recorded under upload.
`lut_build_seconds` and `lut_products` of the LUT summary report the cumulative host build seconds and the number of Products built; the full-round time includes table building.
The `lut_utilisation` of each Product (same field name in split visits) records per left/right side the actual number of outputs, the number of tiles and
`outputs/(tiles*256)`; for a side that does not exist the utilisation is null, for an existing but empty dummy slab it is `1/256`.

First copy the whole working tree (including the new top-level modules) to the cluster. Run the following commands there; locally only syntax checks are done.
In the repository root on the cluster set `TREE=$PWD` (pointing to the complete new working tree). First submit the small case to an H100:

```bash
TREE=$PWD
PY=${EDC_ROOT}/venv/bin/python
export EDC_TREE="$TREE" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
export EDC_CACHE="$TREE/bench/dmrg_gpu/slab_split/runs/check_cache"
mkdir -p "$EDC_CACHE"
CHECK_JOB=$(sbatch --parsable --job-name=slab-lut-check --partition=general-gpu \
  --account=<your-account> --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:h100:1 --mem=16G --time=00:15:00 \
  --output="$TREE/bench/dmrg_gpu/slab_split/runs/check-%j.log" \
  --wrap="\"$PY\" \"$TREE/bench/dmrg_gpu/slab_split/check_lut.py\"")
echo "$CHECK_JOB"
```

`check_lut.py` uses YC6 `(2,3)`, D=48, nup=8, K=0, seed=0, checks three random vectors at the layer of every solve,
and at every solve compares the vectorised host table, the uploaded table and `_tables_reference`, which keeps the original Python loop,
requiring identical shape, dtype and bytes for every table; the reference serves only this check and is not part of the production build path.
It captures SL first and then constructs SR in the shared memory, requiring `np.array_equal` and identical bit patterns, and prints the largest difference on failure;
the slab is filled with NaN before every build. The full schedule compares per-pass energies, product counts and the final true residual, and also verifies the nine-stage reconciliation of the LUT split.
Truncation must occur, and every layer must be covered. It prints the utilisation of the left and right sides of layers 2/4/6, weighted by the actual call counts of each Product;
when the small model has no such layer or side it prints n/a, and the size of the small model is not changed. It can also be run inside a CPU allocation on the cluster with
`PYTHONPATH="$TREE/bench/dmrg_gpu/fakecupy:$TREE" "$PY" "$TREE/bench/dmrg_gpu/slab_split/check_lut.py"`;
fakecupy only verifies the logic and cannot replace bit-level validation of grouped cuBLAS and CUDA on a real GPU.

After the check job has succeeded and its log ends with `PASS: LUT checks complete`, submit the YC8 paired job:

```bash
cd "$TREE/bench/dmrg_gpu/slab_split"
sbatch yc8_lut_pair.sbatch
```

Like `yc8_pair.sbatch`, the job copies an independent tree from the historical `$baseline/clean` to `runs/<jobid>/clean`,
verifies `engine.sha256` first, and then installs the top-level LUT module, the split observer and the LUT split module.
On the same H100 with 4 cores, each variant is warmed up once, then three pairs run in the order A B, B A, A B: A=`1slabsplit`, B=`1slablutsplit`.
The input is still `5 4 2400 28 0`, seed=0. Any failed run stops the job.

The preregistered criteria are written in `lut_pair_assess.py`: all eight runs must agree exactly with the archived reference in energy, true residual, product count and
per-pass trajectory; the nine-stage category totals and per-pass timings of every run must reconcile within 1e-6 s;
the slab time must drop in all three pairs, and the median relative reduction over the pairs must strictly exceed 1% to count as a gain.
`lut_pair_assessment.json` lists per pair the total slab time, full-round/process wall time and, for layers 2/4/6, the left/right build seconds, output counts and seconds per output,
and reports per run `lut_build_seconds`, `lut_products`, `upload_seconds`, table memory and pool peak.
For the left and right sides of layers 2/4/6 the LUT also reports `call_weighted_utilisation`: the utilisation of each Product averaged with the apply call counts as weights.
The 256-column tiling aligned with label rows stays unchanged; if small-width labels dominate the calls, packing could reduce idle lanes at the ends of rows,
but the utilisation should be looked at first, and whether changing the index and memory-access layout is worthwhile decided separately.
Missing files, a non-grouped CUDA path, mismatched counts or any failed threshold cannot PASS; the assessor then returns nonzero.


### Measured (2026-11-26)

- **Bit-level check (<node>):** 820 PASS, 0 FAIL. For every layer of every solve: vectorised table = loop reference table = uploaded table; SL and SR are bit-identical to the original kernels (three sets of random vectors, and entries without a match); the energies, Rayleigh quotients, true residuals, product counts and per-pass trajectories of 1slab / 1slablut / 1slablutsplit are all identical.
- **YC8 D=2400, three pairs on the same card (<node>):** all preregistered criteria pass. slab 39.20 → 21.58 s, a reduction of 45.0% in each of the three pairs; all eight runs agree with the reference, and the reconciliation passes. Left build per output 2.0e-11 → 1.0e-11 s (utilisation 97–99%), right build 2.2e-11 → 1.2–1.3e-11 s (utilisation 74–77%).
- **The full round is only 0.5–6.1 s faster:** host table building `lut_build` takes 10.6, 14.3 and 15.9 s per round (warm-up 22.0 s), eating most of the slab gain and varying between rounds; uploading the tables raises upload from 0.51 s to 1.46 s. Without table building the lookup-table version would take about 84 s per full round (original 100.5–100.9 s). The next step is to move table building to the device, or to reuse the tables across solves.
