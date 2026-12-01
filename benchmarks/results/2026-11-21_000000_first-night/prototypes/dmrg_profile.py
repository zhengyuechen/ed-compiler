#!/usr/bin/env python3
"""Exploratory diagnostic (assistant, 2026-11-20): where does two-site DMRG time go at moderate bond
dimension with Abelian charge conservation, on mainstream benchmark models (TeNPy, compiled helper)?

Models follow the DMRG software benchmark arXiv:2607.28369: spin-1 Heisenberg chain and
Fermi-Hubbard chain (U/t = 8, half filling), L = 100, open boundaries.

Usage: python dmrg_profile.py <heis1|hubbard> <chi> [L]
Thread count of Accelerate BLAS is set from outside with VECLIB_MAXIMUM_THREADS.
"""
import sys, os, time, json, cProfile, pstats
import numpy as np
import tenpy
import tenpy.linalg.np_conserved as npc
import tenpy.tools.optimization as topt
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg
from tenpy.algorithms.mps_common import TwoSiteH

MODEL, CHI = sys.argv[1], int(sys.argv[2])
L = int(sys.argv[3]) if len(sys.argv) > 3 else 100


def build():
    if MODEL == 'heis1':
        from tenpy.models.spins import SpinChain
        m = SpinChain(dict(L=L, S=1.0, Jx=1., Jy=1., Jz=1., bc_MPS='finite', conserve='Sz'))
    else:
        from tenpy.models.hubbard import FermiHubbardChain
        m = FermiHubbardChain(dict(L=L, t=1., U=8., mu=0., bc_MPS='finite', cons_N='N', cons_Sz='Sz'))
    psi = MPS.from_product_state(m.lat.mps_sites(), ['up', 'down']*(L//2), bc='finite')
    return m, psi


_records = None
_orig_tensordot = npc.tensordot


def _gemm_list(a, b, axes):
    """Block-level matrix products that a block-sparse tensordot has to perform."""
    if isinstance(axes, int):
        ax_a, ax_b = list(range(a.rank-axes, a.rank)), list(range(axes))
    else:
        ax_a, ax_b = axes
        ax_a = a.get_leg_indices(ax_a if isinstance(ax_a, (list, tuple)) else [ax_a])
        ax_b = b.get_leg_indices(ax_b if isinstance(ax_b, (list, tuple)) else [ax_b])
    keep_a = [i for i in range(a.rank) if i not in ax_a]
    keep_b = [i for i in range(b.rank) if i not in ax_b]
    by_key = {}
    for j, blk in enumerate(b._data):
        by_key.setdefault(tuple(int(q) for q in b._qdata[j, ax_b]), []).append(blk.shape)
    out = []
    for i, blk in enumerate(a._data):
        key = tuple(int(q) for q in a._qdata[i, ax_a])
        sa = blk.shape
        m = int(np.prod([sa[x] for x in keep_a])) if keep_a else 1
        k = int(np.prod([sa[x] for x in ax_a]))
        for sb in by_key.get(key, ()):
            n = int(np.prod([sb[x] for x in keep_b])) if keep_b else 1
            out.append((m, k, n))
    return out


def _recording_tensordot(a, b, axes=2):
    if _records is None:
        return _orig_tensordot(a, b, axes)
    gemms = _gemm_list(a, b, axes)
    t0 = time.perf_counter()
    res = _orig_tensordot(a, b, axes)
    _records.append((time.perf_counter()-t0, gemms, len(a._data), len(b._data)))
    return res


def gemm_replay_seconds(shapes, dtype):
    """Time of the same list of matrix products done by bare numpy on contiguous arrays."""
    rng = np.random.default_rng(0)
    total, per = 0.0, {}
    from collections import Counter
    for (m, k, n), count in Counter(shapes).items():
        x = rng.standard_normal((m, k)).astype(dtype)
        y = rng.standard_normal((k, n)).astype(dtype)
        reps = max(3, min(2000, int(2e-3/max(1e-7, 2e-10*m*k*n))))
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(reps):
                x @ y
            best = min(best, (time.perf_counter()-t0)/reps)
        per[(m, k, n)] = best
        total += best*count
    return total


def peak_gemm_gflops(dtype):
    n = 1500
    x = np.random.default_rng(1).standard_normal((n, n)).astype(dtype)
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter(); x @ x; best = min(best, time.perf_counter()-t0)
    return 2*n**3/best/1e9


def main():
    global _records
    out = dict(model=MODEL, chi=CHI, L=L, tenpy=tenpy.__version__, compiled_helper=topt.have_cython_functions,
               veclib_threads=os.environ.get('VECLIB_MAXIMUM_THREADS'))
    m, psi = build()
    params = dict(mixer=True, mixer_params=dict(amplitude=1e-4, decay=2., disable_after=3),
                  chi_list={0: max(CHI//8, 16), 1: max(CHI//4, 16), 2: max(CHI//2, 16), 3: CHI},
                  trunc_params=dict(svd_min=1e-10), max_sweeps=5, min_sweeps=5, max_E_err=1e-14,
                  combine=True)
    eng = dmrg.TwoSiteDMRGEngine(psi, m, params)
    t0 = time.time()
    energy, _ = eng.run()
    out['rampup_seconds'] = time.time()-t0
    out['energy_after_ramp'] = float(energy)
    out['chi_reached'] = int(max(psi.chi))
    # one more sweep at the final bond dimension, profiled
    npc.tensordot = _recording_tensordot
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable(); eng.sweep(); prof.disable()
    out['sweep_seconds_profiled'] = time.perf_counter()-t0
    stats = pstats.Stats(prof)
    want = {'tensordot': 0.0, 'svd': 0.0, 'run': 0.0, 'matvec': 0.0, 'update_local': 0.0,
            'combine_legs': 0.0, 'split_legs': 0.0, 'transpose': 0.0, 'eigh': 0.0, 'qr': 0.0}
    cum = {}
    for (fn, line, name), (cc, nc, tt, ct, callers) in stats.stats.items():
        short = os.path.basename(fn)+':'+name
        cum[short] = cum.get(short, 0.0)+ct
    top = sorted(cum.items(), key=lambda kv: -kv[1])[:28]
    out['profile_top_cumulative'] = [[k, round(v, 3)] for k, v in top]
    # one sweep without the profiler for an honest wall time
    npc.tensordot = _orig_tensordot
    t0 = time.perf_counter(); eng.sweep(); out['sweep_seconds'] = time.perf_counter()-t0
    out['energy'] = float(m.H_MPO.expectation_value(psi)) if hasattr(m.H_MPO, 'expectation_value') else None
    # effective Hamiltonian at the centre bond
    i0 = L//2-1
    eff = TwoSiteH(eng.env, i0, combine=True)
    theta = eff.combine_theta(psi.get_theta(i0, n=2))
    dtype = theta.dtype
    out['dtype'] = str(dtype)
    out['theta_blocks'] = len(theta._data)
    out['theta_block_shapes'] = sorted((list(b.shape) for b in theta._data), key=lambda s: -s[0]*s[1])[:12]
    out['theta_dense_shape'] = list(theta.shape)
    out['mpo_bond_dimension'] = int(m.H_MPO.chi[i0+1])
    for _ in range(3):
        eff.matvec(theta)
    reps = 30
    t0 = time.perf_counter()
    for _ in range(reps):
        eff.matvec(theta)
    out['matvec_seconds'] = (time.perf_counter()-t0)/reps
    npc.tensordot = _recording_tensordot
    _records = []
    eff.matvec(theta)
    rec, _records = _records, None
    npc.tensordot = _orig_tensordot
    shapes = [g for _, gl, _, _ in rec for g in gl]
    out['tensordot_calls_per_matvec'] = len(rec)
    out['tensordot_seconds_per_matvec'] = float(sum(r[0] for r in rec))
    out['gemm_count_per_matvec'] = len(shapes)
    flops = float(sum(2.0*a*b*c for a, b, c in shapes))
    out['gemm_flops_per_matvec'] = flops
    big = np.array([max(s) for s in shapes]); vol = np.array([s[0]*s[1]*s[2] for s in shapes], float)
    out['gemm_maxdim_percentiles_10_50_90_100'] = [int(np.percentile(big, p)) for p in (10, 50, 90, 100)]
    out['gemm_fraction_all_dims_le_16'] = float(np.mean(big <= 16))
    out['gemm_fraction_all_dims_le_64'] = float(np.mean(big <= 64))
    out['flop_share_of_largest_10pct_gemms'] = float(np.sort(vol)[::-1][:max(1, len(vol)//10)].sum()/vol.sum())
    out['gemm_replay_seconds'] = gemm_replay_seconds(shapes, dtype)
    out['peak_gemm_gflops'] = peak_gemm_gflops(dtype)
    out['flop_limited_seconds'] = flops/(out['peak_gemm_gflops']*1e9)
    out['achieved_gflops_in_matvec'] = flops/out['matvec_seconds']/1e9
    # dense equivalent: same tensors without block structure
    td = theta.to_ndarray(); lh = eff.LHeff.to_ndarray(); rh = eff.RHeff.to_ndarray()
    out['dense_shapes'] = [list(lh.shape), list(td.shape), list(rh.shape)]
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
