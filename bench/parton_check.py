#!/usr/bin/env python3
"""Measure the direct projection on CPU or GPU; outputs one JSON record.

Example: python bench/parton_check.py --device gpu -- 1,2 -3,2
This measures one explicitly selected mean-field sector, not ED levels.
"""
import argparse
import json
import pathlib
import resource
import sys
import time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import edc_lattices
import edc_dsf
import edc_parton


def vector(text):
    values = tuple(map(int, text.split(',')))
    if len(values) != 2:
        raise argparse.ArgumentTypeError('expected two comma-separated integers')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('T1', type=vector); parser.add_argument('T2', type=vector)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--sector', type=vector, default=(0, 0))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--chunk', type=int, default=None, help='override automatic device chunk size')
    args = parser.parse_args()
    start = time.perf_counter()
    tor = edc_parton.KTorus(args.T1, args.T2)
    cl = edc_lattices.LatticeCluster('kagome', args.T1, args.T2)
    h = edc_parton.hopping(tor, cl, args.sector, args.seed)
    energy, occ = edc_parton.occupied_orbitals(h, cl.N//2)
    model = cl.heisenberg(1.)
    engine = edc_dsf.TranslationSector(model, cl.N//2, cl, (0., 0.), device=args.device, stored=False)
    setup = time.perf_counter() - start
    start = time.perf_counter()
    norm = edc_parton.full_projected_norm(engine, occ, occ, args.chunk)
    elapsed_norm = time.perf_counter() - start
    start = time.perf_counter()
    _, sector_norm, fraction = edc_parton.project(engine, occ, occ, norm, args.chunk)
    if args.device == 'gpu': engine.xp.cuda.Stream.null.synchronize()
    rec = dict(N=cl.N, T1=args.T1, T2=args.T2, device=args.device,
               sector=args.sector, seed=args.seed, k=[0, 0], dimension=engine.dim,
               mf_gap=float(energy[cl.N//2]-energy[cl.N//2-1]),
               full_norm=norm, sector_norm=sector_norm, momentum_fraction=fraction,
               seconds=dict(setup=setup, full_norm=elapsed_norm, projection=time.perf_counter()-start),
               max_rss_raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               max_rss_units='bytes on macOS; KiB on Linux')
    if args.device == 'gpu':
        pool = engine.xp.get_default_memory_pool()
        rec['gpu_memory_pool_bytes'] = int(pool.total_bytes())
        rec['gpu_memory_pool_note'] = 'current pool allocation, not peak device memory'
    print(json.dumps(rec, indent=2))

if __name__ == '__main__': main()
