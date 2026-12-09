#!/usr/bin/env python3
"""MPO size of edc.qcdmrg on an active-space export, without any DMRG: per orbital order and S^2 penalty, the channels
D_W of every cut, the channel kinds at the largest cut, the Hermitian-folded count (self-adjoint channels + pairs; the
cuts closed under the adjoint), nnz of every site tensor, the combined two-site terms of every bond (Heff2) and their
mean in-degree, the number of (n_up, n_down, k) labels N_sec and the Schmidt capacity of every cut for each sector file,
and the environment memory sum_c D_W(c) M_c^2 / N_eff,2(c) x 8 B (one environment per cut, M_c = min(M, capacity),
N_eff,2(c) = min(N_eff,2, N_sec(c))) for M = 1000-8000 and N_eff,2 = 200 and 75, unfolded and folded.

    python bench/dmrg/qcdmrg/mpo_probe.py --npz A.npz [B.npz ...] [--orders default,k_grouped,eps_asc,eps_centered]
        [--penalties 0,0.3] [--json out.json]

The first file gives the model (all files must share it); every file gives a sector for N_sec.  Orders:
  default       the export order;
  k_grouped     orbitals of the same momentum next to each other, groups by their lowest eps, eps ascending inside;
  eps_asc       eps ascending;
  eps_centered  the orbitals closest to the Fermi level (between the N/2-th and N/2+1-th lowest eps, N the electrons
                of the first file; ties by larger f) in the middle of the chain, alternating outwards.
"""
import argparse
import collections
import json
import time

import numpy as np

from edc.qcdmrg.model import load_npz, build_mpo, adjoint
from edc.qcdmrg.bond import Space
from edc.qcdmrg.engine import Heff2


def orders(model, nel):
    K, eps, f, kp = model.K, model.eps, model.f, model.kp
    out = {'default': np.arange(K)}
    groups = sorted(set(kp.tolist()), key=lambda k: (eps[kp == k].min(), k))
    out['k_grouped'] = np.concatenate([np.nonzero(kp == k)[0][np.argsort(eps[kp == k], kind='stable')] for k in groups])
    out['eps_asc'] = np.argsort(eps, kind='stable')
    s = np.sort(eps); h = nel // 2
    ef = 0.5*(s[h-1] + s[h]) if 0 < h < K else s[min(h, K-1)]
    rank = np.lexsort((-f, np.abs(eps - ef)))                        # closest to the Fermi level first
    chain = collections.deque()
    for i, o in enumerate(rank):
        (chain.append if i % 2 == 0 else chain.appendleft)(int(o))
    out['eps_centered'] = np.array(chain, dtype=np.int64)
    for o in out.values():
        assert sorted(o.tolist()) == list(range(K))
    return out


def fold_counts(keys, mom):
    """(self-adjoint channels + pairs, channels whose adjoint is not at the same cut)."""
    ks = set(keys)
    selfadj = sum(1 for k in keys if adjoint(k, mom) == k)
    paired = sum(1 for k in keys if adjoint(k, mom) != k and adjoint(k, mom) in ks)
    missing = sum(1 for k in keys if adjoint(k, mom) not in ks)
    return selfadj + paired // 2 + missing, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', nargs='+', required=True)
    ap.add_argument('--orders', default='default,k_grouped,eps_asc,eps_centered')
    ap.add_argument('--penalties', default='0,0.3')
    ap.add_argument('--Ms', default='1000,2000,4000,8000')
    ap.add_argument('--neff', default='200,75')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    model, sec0, _ = load_npz(a.npz[0])
    sectors = []
    for fn in a.npz:
        m, sec, _ = load_npz(fn)
        assert m.K == model.K and np.array_equal(m.kp, model.kp) and np.allclose(m.eps, model.eps), fn
        sectors.append((f"({sec['n_up']},{sec['n_down']}) q{sec['q']}", sec))
    ords = orders(model, sec0['n_up'] + sec0['n_down'])
    Ms = [int(x) for x in a.Ms.split(',')]; neffs = [float(x) for x in a.neff.split(',')]
    print(f'model: K = {model.K}, N_c = {model.mom.n}, shape {model.mom.shape}, g = U/N_c = {model.g}', flush=True)
    out = dict(K=model.K, Nc=model.mom.n, shape=list(model.mom.shape), runs=[])
    for oname in a.orders.split(','):
        order = ords[oname]
        kps = model.kp[order]
        nsec = {}
        for sname, sec in sectors:
            t0 = time.time()
            sp = Space(model.mom, sec['n_up'], sec['n_down'], sec['q'], kps)
            nsec[sname] = dict(n_sec=[int(len(x)) for x in sp.allowed], capacity=[float(c.sum()) for c in sp.cap])
            ns = nsec[sname]['n_sec']
            print(f'[{oname}] sector {sname}: N_sec max {max(ns)} at cut {int(np.argmax(ns))}, middle {ns[model.K//2]} '
                  f'({time.time()-t0:.1f} s)', flush=True)
        for pen in [float(x) for x in a.penalties.split(',')]:
            t0 = time.time()
            mpo = build_mpo(model, order, h=1.0, s2=pen)
            tb = time.time()-t0
            DW = mpo.DW
            peak = int(np.argmax(DW))
            kinds = collections.Counter(k[0] for k in mpo.keys[peak])
            fold = [fold_counts(k, model.mom) for k in mpo.keys]
            nnz = [int(len(W.val)) for W in mpo.W]
            t0 = time.time()
            hterms, hin = [], []
            for p in range(model.K-1):
                hf = Heff2(mpo.W[p], mpo.W[p+1])
                hterms.append(int(hf.nterms)); hin.append(float(hf.nterms/max(len(hf.gb), 1)))
            th = time.time()-t0
            run = dict(order=oname, penalty=pen, DW=DW, peak_cut=peak, DW_peak=DW[peak], DW_mean=float(np.mean(DW)),
                       DW_middle=DW[model.K//2], kinds_at_peak=dict(kinds), DW_fold=[f[0] for f in fold],
                       unpaired=[f[1] for f in fold], nnz_W=nnz, heff2_terms=hterms, heff2_in_degree=hin,
                       seconds_mpo=tb, seconds_heff2=th, sectors=nsec, vram_gb={})
            for sname in nsec:
                ns = np.array(nsec[sname]['n_sec'], dtype=np.float64); cap = np.array(nsec[sname]['capacity'])
                for M in Ms:
                    for ne in neffs:
                        Mc = np.minimum(M, cap)
                        s2 = Mc**2/np.maximum(np.minimum(ne, ns), 1.0)
                        run['vram_gb'][f'{sname} M={M} Neff2={ne:g}'] = dict(
                            unfolded=float(np.sum(np.array(DW)*s2)*8/1e9),
                            folded=float(np.sum(np.array(run['DW_fold'])*s2)*8/1e9))
            out['runs'].append(run)
            print(f'[{oname}, penalty {pen}] D_W peak {DW[peak]} at cut {peak}, middle {DW[model.K//2]}, mean '
                  f'{np.mean(DW):.1f}; folded peak {max(run["DW_fold"])}, cuts not closed under the adjoint '
                  f'{sum(1 for u in run["unpaired"] if u)}; kinds at the peak {dict(sorted(kinds.items()))}', flush=True)
            print(f'    nnz(W) max {max(nnz)} total {sum(nnz)}; Heff2 terms max {max(hterms)} mean {np.mean(hterms):.0f}, '
                  f'in-degree mean {np.mean(hin):.2f} max {max(hin):.2f}; build {tb:.1f} s, Heff2 {th:.1f} s', flush=True)
            for key, v in run['vram_gb'].items():
                if key.startswith(sectors[0][0]):
                    print(f'    env memory {key}: {v["unfolded"]:.1f} GB unfolded, {v["folded"]:.1f} GB folded', flush=True)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
