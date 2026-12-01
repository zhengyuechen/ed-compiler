# Host-table caches of edc_sub: before/after measurement

The block scan of `kq0.py` (the kagome q = 0 response jobs: every block of `edc_hubbard_sym.sectors` at S_z = 0 and 1,
`SubEngine(..., device='gpu', point_ops, stored='partial', reserve_vectors=4)`) measured with two code trees: `base`
(main at da65813) and `new` (this branch).  Results: `research/ed-compiler-benchmarks/results/2026-11-26_subengine-cache/`.

| script | what it measures |
|---|---|
| `bench_host.py CODE out.json [cluster=3,0,-2,4] [reps=5] [fresh=1]` | host preparation only (device set-up stubbed): `tables_seconds` per block, sha256 of the generated source and of every host table, for byte comparison of two trees |
| `../sub_host_cache.py` | cached against uncached in one process, interleaved clusters and sectors, LRU eviction, release of the cluster memo |
| `gpu_phases.py CODE out.json JSON` | per block on one GPU: host, device set-up, stored build, solve (kq0 tolerances), synchronised Hv (min of 5), free |
| `lay_prep.py CODE out.json` | LayoutEngine 36d Gamma X0 flip=+1: the pair-word (W) loop, `dry=True`, one full GPU block |
| `ab.sbatch` | the the cluster job: `kq0.py` of r2-q0-small unchanged with `EDC_CODE=base|new`, cold (empty `CUPY_CACHE_DIR`) then warm in the order A B B A; phases cold and warm; 36b phases; LayoutEngine; the regression tests |
| `analyze_ab.py RUN REF` | tables from the fetched run folder; block energies, iterations and dimensions against the reference job |

`gpu_phases.py` replaces `cupy.RawModule` to count modules, but a RawModule compiles lazily (at the first
`get_function`), so NVRTC time and loads from the disk cache fall into `device` (main module) and `stored` (stored module);
cold minus warm of those two columns is the compile time.

Reproduce (the cluster, trees unpacked in `${EDC_ROOT}/subcache/{base,new}`):

    cd ${EDC_ROOT}/subcache/runs/ab && sbatch ../../scripts/ab.sbatch
    python3 analyze_ab.py RUN_DIR REF_DIR        # REF_DIR: blocks_*.json and result.json of 4718191

Host only (any machine with numpy):

    python bench_host.py BASE_TREE base36b.json reps=5
    python bench_host.py NEW_TREE new36b.json reps=5
