"""Host-only geometry and independent full-basis translation projector checks."""
import itertools
import pathlib
import sys
import unittest
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'explore/kagome_gap/parton_ref'))
import mf
import gutz
import ed
import edc.lattice.clusters as lattice
import edc.ed.dsf as dsf
import edc.ed.parton as parton

CASES = {'12': ((2, 0), (0, 2)), '18a': ((2, -1), (0, 3)),
         '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)),
         '24c': ((2, 0), (0, 4)), '24x1': ((1, 1), (0, 8))}


class Checks(unittest.TestCase):
    def test_byte_permutation(self):
        rng = np.random.default_rng(1729)
        for n in (12, 24, 30, 36):
            for _ in range(8):
                perm = rng.permutation(n)
                states = rng.integers(0, 1 << n, size=1024, dtype=np.uint64)
                expected = np.zeros_like(states)
                for old, new in enumerate(perm):
                    expected |= ((states >> np.uint64(old)) & np.uint64(1)) << np.uint64(new)
                np.testing.assert_array_equal(parton._permute(states, perm, np), expected)

    def test_vacua_reference_table(self):
        import csv
        import os
        table = ROOT / 'explore/kagome_gap/parton_ref/summary_table.csv'
        with table.open() as f:
            rows = {r['cluster']: r for r in csv.DictReader(f)}
        names = tuple(os.environ.get('PARTON_TEST_CLUSTERS', '12').split(','))
        keys = ('E0', 'n_closed_sectors', 'GS_weight_in_span_of_Z2_vacua',
                'best_vacuum_like_level_E_minus_E0', 'its_weight_in_span_of_vacua',
                'max_single_sector_vacuum_GS_overlap2')
        for name in names:
            with self.subTest(cluster=name):
                # the sandbox listed only its few lowest S_z = 0 states (ed_params: 4 at 24 sites); its "best vacuum-like level" is
                # the best among the singlets it listed, i.e. with E - E0 up to these windows (from its g2_dsl_*.json level lists)
                window = dict(zip(('12', '18a', '18b', '24', '24c', '24x1'), (0.48244, 0.251225, 0.266775, 0.072393, 0.098808, 0.072866)))[name]
                result = parton.analyse_vacua(*CASES[name], window=window)['models'][0]
                for key in keys:
                    actual_key = {'GS_weight_in_span_of_Z2_vacua': 'GS_weight_in_span_of_vacua', 'best_vacuum_like_level_E_minus_E0': 'best_in_window_E_minus_E0',
                                  'its_weight_in_span_of_vacua': 'best_in_window_weight'}.get(key, key)
                    tolerance = 5e-5 if key != 'E0' else 5e-9
                    self.assertAlmostEqual(result[actual_key], float(rows[name][key]), delta=tolerance, msg=key)

    def test_geometry(self):
        for name, vectors in CASES.items():
            with self.subTest(name=name):
                tor = parton.KTorus(*vectors); cl = lattice.LatticeCluster('kagome', *vectors)
                mp = parton.site_map(tor, cl)
                self.assertEqual(len(set(mp)), tor.N)
                bonds = set(cl.bonds(1))
                for a, b in tor.bonds:
                    self.assertIn(tuple(sorted((mp[a], mp[b]))), bonds)

    def test_refusal(self):
        tor = parton.KTorus((1, 0), (0, 2))
        cl = lattice.LatticeCluster('kagome', (1, 0), (0, 2))
        with self.assertRaises(ValueError): parton.site_map(tor, cl)
        tor = parton.KTorus((2, 0), (0, 2))
        cl = lattice.LatticeCluster('kagome', (1, 0), (0, 4))
        with self.assertRaises(ValueError): parton.site_map(tor, cl)

    def test_full_basis(self):
        # Each projector is explicitly expanded into the full sandbox basis,
        # independent of the representative summation in parton.project.
        for name in ('12', '18a', '18b'):
            vectors = CASES[name]; tor = mf.KTorus(*vectors)
            pt = parton.KTorus(*vectors); cl = lattice.LatticeCluster('kagome', *vectors)
            mp = parton.site_map(pt, cl); N = tor.N; n = N//2
            states = ed.sector_states(N, n).astype(np.uint64)
            U, D, signs = gutz.site_lists(states.astype(np.int64), N)
            inv = sum(mp[i] > mp[j] for i in range(N) for j in range(i+1, N)) % 2
            model = cl.heisenberg(1)
            engines = [dsf.TranslationSector(model, n, cl, k, stored=False) for k in cl.momenta()]
            zero = next(e for e in engines if np.allclose(e._chars_all, 1))
            for seed, sector in itertools.chain(((None, p) for p in itertools.product((0, 1), repeat=2)), ((7, (0, 0)),)):
                if seed is None:
                    _, phi = gutz.orbitals(tor, *sector)
                else:
                    import gutz2
                    x, bi = gutz2.bond_signs(tor, seed=seed)
                    _, phi = gutz2.orbitals(tor, x, bi, *sector, -1)
                occ = phi[:, :n]
                sandbox = gutz.projected_gs(phi, n, U, D, signs)
                orbital_edc = np.empty_like(occ); orbital_edc[mp] = occ
                full = sandbox * ((-1)**inv)
                expected_norm = np.linalg.norm(full)
                measured_norm = parton.full_projected_norm(zero, orbital_edc, orbital_edc)
                self.assertAlmostEqual(expected_norm, measured_norm, delta=1e-12)
                fractions = 0.
                for eng in engines:
                    got, norm, fraction = parton.project(eng, orbital_edc, orbital_edc, measured_norm)
                    # Reconstruct P_k columns from group action on engine reps,
                    # then compare their dot product with the full sandbox state.
                    reps = eng.arrs['ST'][:eng.dim]
                    expanded = np.zeros(len(states), complex)
                    for p, ch in zip(eng._perms, eng._chars_all):
                        y = parton._permute(reps, p, np)
                        down = np.zeros(len(y), np.uint64)
                        for old in range(N):
                            down |= (1-((y >> np.uint64(eng._new[mp[old]])) & np.uint64(1))) << np.uint64(old)
                        idx = np.searchsorted(states, down)
                        h = dsf._stabilisers(eng, reps)
                        np.add.at(expanded, idx, ch.conjugate() * got / np.sqrt(len(eng._perms)*h))
                    # Apply the projector independently by translating every full state.
                    target = np.zeros(len(states), complex)
                    for p, ch in zip(eng._perms, eng._chars_all):
                        trans = np.zeros(len(states), np.uint64)
                        for old in range(N):
                            new_edc = eng._order[p[eng._new[mp[old]]]]
                            new_sandbox = int(np.flatnonzero(mp == new_edc)[0])
                            trans |= ((states >> np.uint64(old)) & np.uint64(1)) << np.uint64(new_sandbox)
                        target[np.searchsorted(states, trans)] += ch.conjugate()*full/len(eng._perms)
                    np.testing.assert_allclose(expanded*norm, target, atol=1e-12, rtol=0,
                                               err_msg=f'{name} {seed} {sector} {eng.momentum}')
                    fractions += fraction
                self.assertAlmostEqual(fractions, 1., delta=1e-11)

    def test_reference_ground_energies(self):
        from scipy.sparse.linalg import LinearOperator, eigsh
        for name in ('12', '18a', '18b'):
            tor = mf.KTorus(*CASES[name]); cl = lattice.LatticeCluster('kagome', *CASES[name])
            reference = ed.Sec(tor.N, tor.N//2, tor.bonds)
            expected = reference.lowest(k=2)[0][0]
            energies = []
            for k in cl.momenta():
                eng = dsf.TranslationSector(cl.heisenberg(1), tor.N//2, cl, k, stored=False)
                dtype = np.float64 if eng.real else np.complex128
                def matvec(x):
                    y = np.empty(eng.dim, dtype=dtype)
                    eng.matvec(np.ascontiguousarray(x, dtype=dtype), y)
                    return y
                op = LinearOperator((eng.dim, eng.dim), matvec=matvec, dtype=dtype)
                energies.append(eigsh(op, k=1, which='SA', tol=1e-11, return_eigenvectors=False)[0])
            self.assertAlmostEqual(min(energies), expected, delta=1e-10, msg=name)

    def test_complex_orbitals_full_basis(self):
        tor = parton.KTorus(*CASES['12']); cl = lattice.LatticeCluster('kagome', *CASES['12'])
        eng = dsf.TranslationSector(cl.heisenberg(1), 6, cl, cl.momenta()[1], stored=False)
        rng = np.random.default_rng(88)
        up = np.linalg.qr(rng.standard_normal((12, 6)) + 1j*rng.standard_normal((12, 6)))[0]
        down = np.linalg.qr(rng.standard_normal((12, 6)) + 1j*rng.standard_normal((12, 6)))[0]
        states = ed.sector_states(12, 6).astype(np.uint64)
        U, D, eps = gutz.site_lists(states.astype(np.int64), 12)
        expected = eps * np.linalg.det(up[U]) * np.linalg.det(down[D])
        words = np.zeros(len(states), np.uint64)
        for i in range(12): words |= (1 - ((states >> np.uint64(i)) & np.uint64(1))) << np.uint64(eng._new[i])
        np.testing.assert_allclose(parton.amplitudes(eng, words, up, down), expected, atol=1e-14)
        got, norm, _ = parton.project(eng, up, down)
        reps = eng.arrs['ST'][:eng.dim]
        full = np.zeros(len(states), complex)
        stabilisers = dsf._stabilisers(eng, reps)
        for perm, chi in zip(eng._perms, eng._chars_all):
            trans = parton._permute(reps, perm, np)
            d = np.zeros(len(trans), np.uint64)
            for i in range(12): d |= (1 - ((trans >> np.uint64(eng._new[i])) & np.uint64(1))) << np.uint64(i)
            np.add.at(full, np.searchsorted(states, d), chi.conjugate()*got*norm/np.sqrt(len(eng._perms)*stabilisers))
        target = np.zeros(len(states), complex)
        for perm, chi in zip(eng._perms, eng._chars_all):
            trans = parton._permute(words, perm, np)
            d = np.zeros(len(trans), np.uint64)
            for i in range(12): d |= (1 - ((trans >> np.uint64(eng._new[i])) & np.uint64(1))) << np.uint64(i)
            target[np.searchsorted(states, d)] += chi.conjugate()*expected / len(eng._perms)
        np.testing.assert_allclose(full, target, atol=1e-12, rtol=0)

    def test_engine_hamiltonian_convention(self):
        vectors = CASES['18a']; tor = mf.KTorus(*vectors)
        pt = parton.KTorus(*vectors); cl = lattice.LatticeCluster('kagome', *vectors)
        mp = parton.site_map(pt, cl); N = tor.N
        k = next(k for k in cl.momenta() if abs(np.sin(k[0])) > .1 or abs(np.sin(k[1])) > .1)
        engine = dsf.TranslationSector(cl.heisenberg(1), N//2, cl, k, stored=False)
        states = ed.sector_states(N, N//2).astype(np.uint64)
        ref = ed.Sec(N, N//2, tor.bonds)
        reps = engine.arrs['ST'][:engine.dim]
        rng = np.random.default_rng(5)
        v = rng.standard_normal(engine.dim) + 1j*rng.standard_normal(engine.dim)
        v /= np.linalg.norm(v)
        image = np.zeros(len(states), complex)
        stab = dsf._stabilisers(engine, reps)
        for perm, chi in zip(engine._perms, engine._chars_all):
            y = parton._permute(reps, perm, np)
            down = np.zeros(len(y), np.uint64)
            for old in range(N):
                down |= (1-((y >> np.uint64(engine._new[mp[old]])) & np.uint64(1))) << np.uint64(old)
            np.add.at(image, np.searchsorted(states, down), chi.conjugate()*v / np.sqrt(len(engine._perms)*stab))
        Hv = np.empty_like(v); engine.matvec(v, Hv)
        expanded_h = np.zeros(len(states), complex)
        for perm, chi in zip(engine._perms, engine._chars_all):
            y = parton._permute(reps, perm, np)
            down = np.zeros(len(y), np.uint64)
            for old in range(N):
                down |= (1-((y >> np.uint64(engine._new[mp[old]])) & np.uint64(1))) << np.uint64(old)
            np.add.at(expanded_h, np.searchsorted(states, down), chi.conjugate()*Hv / np.sqrt(len(engine._perms)*stab))
        np.testing.assert_allclose(expanded_h, ref.matvec(image), atol=1e-12, rtol=0)

    def test_hopping_reference_and_complex(self):
        import gutz2
        vectors = CASES['12']; tor = mf.KTorus(*vectors)
        pt = parton.KTorus(*vectors); cl = lattice.LatticeCluster('kagome', *vectors)
        mp = parton.site_map(pt, cl)
        for seed in (None, 7):
            x, bi = gutz2.bond_signs(tor, seed=seed)
            for sec in itertools.product((0, 1), repeat=2):
                _, phi = gutz2.orbitals(tor, x, bi, *sec, -1)
                h = parton.hopping(pt, cl, sec, seed)
                hs = h[np.ix_(mp, mp)]
                eig = np.linalg.eigvalsh(hs)
                np.testing.assert_allclose(hs @ phi, phi * eig, atol=1e-12)
        h = np.diag(np.arange(cl.N, dtype=float)).astype(complex)
        h[0, 1] = 1j; h[1, 0] = -1j
        e, phi = parton.occupied_orbitals(h, cl.N//2)
        np.testing.assert_allclose(h @ phi, phi * e[:cl.N//2], atol=1e-12)
        with self.assertRaises(ValueError): parton.occupied_orbitals(h + 1j*np.eye(cl.N), cl.N//2)

    def test_complex_span(self):
        s = np.array([[1, 1j], [0, 1]], complex)
        weights, rank = parton.span_weights(s, np.eye(2, dtype=complex))
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(weights, [1, 1], atol=1e-12)

if __name__ == '__main__': unittest.main()
