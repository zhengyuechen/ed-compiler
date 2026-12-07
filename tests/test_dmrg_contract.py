#!/usr/bin/env python3
"""Physics and cache-safety checks for optional DMRG contraction planning.

Run with one BLAS/OpenMP thread.  Small MPS states are reconstructed in the
original spin basis and their full Hamiltonian residuals are checked, independently
of the generated layer contractions.  Both seeds use the same baseline schedule.
"""
import ctypes
import json

import numpy as np

import edc.dmrg.layer as ed
from edc.dmrg.contract import PlanFactory


def spin_state(eng):
    """Expand a small layer MPS back to little-endian computational spin order."""
    assert eng.model.lat.N <= 18
    psi = np.ones((1, 1), dtype=complex)
    for r, p in enumerate(eng.plan):
        kd = eng.model.kinds[eng.model.site_kind[r]]
        left = np.concatenate(([0], np.cumsum(p.DL)))
        right = np.concatenate(([0], np.cumsum(p.DR)))
        tensor = np.zeros((int(left[-1]), kd.S, int(right[-1])))
        for i in range(p.nL):
            if not p.DL[i]:
                continue
            mat = eng.M[r][p.Moff[i]:p.Moff[i+1]].reshape(p.DL[i], p.C[i])
            for s in range(kd.S):
                j = p.mr[i, s]
                if j < 0 or p.cst[i, s] < 0:
                    continue
                a = p.cst[i, s]
                tensor[left[i]:left[i+1], s, right[j]:right[j+1]] = mat[:, a:a+p.DR[j]]
        physical = np.einsum('ps,asb->apb', kd.Ur, tensor, optimize=True)
        psi = np.tensordot(psi, physical, axes=(1, 0)).transpose(1, 0, 2).reshape(-1, int(right[-1]))
    return psi[:, 0]


def spin_action(model, psi):
    states = np.arange(psi.size, dtype=np.int64)
    out = np.zeros_like(psi)
    for i, j, coupling in model.lat.global_bonds():
        opposite = ((states >> i) ^ (states >> j)) & 1
        out += (coupling * model.Delta * (0.25 - 0.5*opposite)) * psi
        src = np.flatnonzero(opposite)
        out[src ^ ((1 << i) | (1 << j))] += (0.5*coupling) * psi[src]
    return out


def check_random_heff(eng):
    """Independent random numerical inputs test every populated layer shape."""
    rng = np.random.default_rng(412)
    for p in eng.plan:
        if not p.c.contract:
            continue
        vector = rng.standard_normal(p.size)
        env = [rng.standard_normal(max(1, int(off[-1]))) for off in
               (p.LHoff, p.GLoff, p.RHoff, p.GRoff, p.Qoff, p.Poff)]
        pointer = p.c.contract
        output = []
        counts = []
        for ptr in (None, pointer):
            p.c.contract = ptr
            c = (ctypes.c_double * 2)()
            eng.lib.counts(c, 1)
            out = np.empty(p.size); u = np.empty(p.size); ou = np.empty(p.size)
            eng.lib.heff(p.ref, *(ed._p(a) for a in env), ed._p(vector), ed._p(out), ed._p(u), ed._p(ou))
            output.append(out)
            eng.lib.counts(c, 0)
            counts.append(list(c))
        p.c.contract = pointer
        assert np.array_equal(output[0], output[1]), 'scheduled H application changed arithmetic'
        assert counts[0] == counts[1], 'operation counters changed'


def main():
    cases = [
        ('square-singlet', ed.square_cylinder(3, 4), 1.0, True, 6, 0),
        ('square-Sz1', ed.square_cylinder(3, 4), 1.0, True, 7, 2),
        ('kagome', ed.kagome_cylinder(3, 2), 1.0, True, 8, 1),
        ('kagome-far-XXZ', ed.kagome_cylinder(3, 2, J2=0.2), 0.7, True, 6, 0),
        ('no-momentum', ed.square_cylinder(3, 4, J2=0.2), 0.8, False, 6, 0),
        ('flat-band', ed.kagome_cylinder(2, 3, tail=True), 1.0, True, 17, 1),
    ]
    summaries = []
    for name, lat, delta, momentum, nup, k in cases:
        model = ed.Model(lat, Delta=delta, momentum=momentum)
        exact = ed.exact_levels(lat.global_bonds(), lat.N, nup, delta,
                                tperm=lat.translation(), c=lat.c)[k] if momentum else ed.exact_levels(lat.global_bonds(), lat.N, nup, delta)
        for seed in (0, 1):
            reference = None
            for mode in ('baseline', 'cached', 'planned'):
                energy, eng, info = ed.ground_state(model, 128, seed=seed, nup=nup, K=k,
                                                   tol=1e-9, contraction=mode)
                psi = spin_state(eng)
                hpsi = spin_action(model, psi)
                norm = float(np.linalg.norm(psi))
                residual = float(np.linalg.norm(hpsi-energy*psi))
                assert abs(norm - 1.0) < 2e-10, (name, mode, norm)
                assert abs(energy-exact) < 2e-8, (name, mode, energy, exact)
                assert residual < 2e-7, (name, mode, residual)
                if reference is None:
                    reference = (energy, info, psi)
                else:
                    assert energy == reference[0]
                    for field in ('energies', 'products', 'bonds', 'discarded', 'dense_multiply_adds', 'slab_multiply_adds'):
                        assert info[field] == reference[1][field], (name, mode, field)
                    assert np.array_equal(psi, reference[2])
                if mode == 'planned':
                    check_random_heff(eng)
                    assert info['contraction_plan']['peak_cache_bytes'] <= info['contraction_plan']['limit_bytes']
                summaries.append(dict(case=name, seed=seed, mode=mode, energy=energy,
                                      exact=exact, error=energy-exact, residual=residual))
            print(json.dumps(summaries[-1]), flush=True)

    # Cached plans own dimension snapshots, even as the live bond sizes change.
    factory = PlanFactory(model, eng.lib, cache_bytes=4096)
    r = 1; old = eng.bond[r].dims.copy()
    p = factory(r, eng.bond[r], eng.bond[r+1])
    nz = np.flatnonzero(old)
    if nz.size:
        eng.bond[r].dims[nz[0]] -= 1
        q = factory(r, eng.bond[r], eng.bond[r+1])
        assert np.array_equal(p.DL, old)
        assert not np.array_equal(p.DL, q.DL)
        eng.bond[r].dims[:] = old
    assert factory.stats()['peak_cache_bytes'] <= 4096
    print('test_dmrg_contract: 36 full solves, two seeds, ED energies, full spin-state residuals, bitwise agreement, cache safety passed')


if __name__ == '__main__':
    main()
