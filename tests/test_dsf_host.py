"""No compilation or eigensolves: brute force translation and index checks."""
import itertools
import unittest
import numpy as np
import edc.lattice.clusters as lattices
import edc.ed.sub as edc_sub
import edc.ed.dsf as dsf


def permute(s, perm):
    return sum(((s >> i) & 1) << j for i, j in enumerate(perm))


class HostChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cl = lattices.LatticeCluster('kagome', (3, 0), (0, 2))
        eng = edc_sub.SubEngine.__new__(edc_sub.SubEngine)
        eng._prepare_host(cls.cl.heisenberg(1), 9, cls.cl, (0., 0.), 'X0', 0,
                          'cpu', None, 22, True, None, ['E'], False)
        eng.cluster, eng.nup, eng.xp, eng.arrs = cls.cl, 9, np, eng.host
        cls.eng = eng

    def test_index_all_orbit_representatives(self):
        e = self.eng; seen = set(); reps = []
        for sites in itertools.combinations(range(18), 9):
            state = sum(1 << i for i in sites)
            if state in seen:
                continue
            orbit = {permute(state, p) for p in e._perms}
            seen.update(orbit); reps.append(min(orbit))
        reps.sort()
        index = dsf.candidate_index(e, np.array(reps, np.uint64))
        self.assertEqual(len(index), len(set(index.tolist())))
        self.assertTrue(np.all((index >= 0) & (index < e.index_bits)))
        # Independent enumeration of the whole candidate space in index order.
        candidates = []
        for top in e.host['QMIN']:
            n = 9-bin(int(top)).count('1')
            if 0 <= n <= 18-e.w:
                candidates += [(int(top) << (18-e.w)) | sum(1 << i for i in bits)
                               for bits in itertools.combinations(range(18-e.w), n)]
        # Lin ordering is integer ordering within each fixed-popcount block.
        candidates = sorted(candidates)
        for r, i in zip(reps, index):
            self.assertEqual(candidates[int(i)], r)
        print(f'checked {len(reps)} orbit representatives against {len(candidates)} candidates')

    def test_target(self):
        self.assertTrue(dsf._equiv(dsf.target_momentum((np.pi/2, 0), (np.pi/2, np.pi/2)), (np.pi, np.pi/2)))
        self.assertFalse(dsf._equiv(dsf.target_momentum((0, 0), (2*np.pi/3, 0)), (-2*np.pi/3, 0)))

    def test_cross_sector_projectors_without_solving(self):
        # Small 2q != 0 torus; build bitmaps and projectors by enumerating orbits.
        cl = lattices.LatticeCluster('square', (3, 0), (0, 2))
        q = (2*np.pi/3, 0.)
        model = cl.heisenberg(1.)
        def sector(k):
            e = edc_sub.SubEngine.__new__(edc_sub.SubEngine)
            e._prepare_host(model, 3, cl, k, 'X0', 0, 'cpu', None, 22, True, None, ['E'], False)
            e.cluster, e.nup, e.xp, e.arrs, e.momentum = cl, 3, np, dict(e.host), k
            e.device, e.devices = 'cpu', None
            reps = []; seen = set()
            for s in range(1 << cl.N):
                if bin(s).count('1') != 3 or s in seen: continue
                images = [permute(s, p) for p in e._perms]; seen.update(images)
                r = min(images)
                if all(abs(e._chars_all[i]-1) < 1e-10 for i, p in enumerate(e._perms) if permute(r, p) == r):
                    reps.append(r)
            reps.sort(); indices = dsf.candidate_index(e, np.array(reps, dtype=np.uint64))
            bits = np.zeros((e.index_bits+63)//64, dtype=np.uint64)
            for idx in indices: bits[int(idx)//64] |= np.uint64(1) << np.uint64(int(idx)%64)
            rank = np.zeros(len(bits), dtype=np.uint64)
            for i in range(1, len(bits)): rank[i] = int(rank[i-1]) + bin(int(bits[i-1])).count('1')
            # ST is indexed by the bitmap order.
            e.arrs.update(BITS=bits, RANK=rank, ST=np.array([r for _, r in sorted(zip(indices, reps))], dtype=np.uint64))
            e.dim = len(reps)
            return e
        def projector(e):
            P = np.zeros((1 << cl.N, e.dim), dtype=complex)
            for j, r in enumerate(e.arrs['ST']):
                for p, ch in zip(e._perms, e._chars_all):
                    P[permute(int(r), p), j] += ch.conjugate()
                P[:, j] /= np.linalg.norm(P[:, j])
            return P
        for k in ((0., 0.), q):
            src = sector(k)
            dst = sector(dsf.target_momentum(k, q))
            wrong = sector((k[0]-q[0], k[1]-q[1]))
            psi = np.arange(1, src.dim+1, dtype=complex)*(1+0.3j)
            psi /= np.linalg.norm(psi)
            P, Q, W = projector(src), projector(dst), projector(wrong)
            f = dsf._form_factor(src, np.arange(1 << cl.N, dtype=np.uint64), q)
            full = f*(P @ psi)
            np.testing.assert_allclose(dsf.sz_q(src, dst, q, psi, chunk=3), Q.conj().T @ full, atol=1e-12)
            self.assertLess(np.linalg.norm(W.conj().T @ full), 1e-12)
            with self.assertRaises(ValueError): dsf.sz_q(src, wrong, q, psi)

    def test_form_factor(self):
        e = self.eng; q = (2*np.pi/3, 0.)
        s = np.uint64(1 << e._new[0]); states = np.array([0, s], np.uint64)
        got = dsf._form_factor(e, states, q)
        phases = np.array([np.exp(1j*np.dot(q, np.array(self.cl.position(i), float))) for i in range(18)])
        np.testing.assert_allclose(got, [-.5*sum(phases), -.5*sum(phases)+phases[0]], atol=1e-13)
        coeff = [1, 0, 0]
        got = dsf._form_factor(e, states, (0, 0), coeff)
        np.testing.assert_allclose(got, [-3, -2], atol=1e-13)

    def test_transverse_coefficient_relabelling(self):
        e = self.eng; q = (2*np.pi/3, 0.)
        coeff = np.array([1+2j, -3j, 2.])
        got = dsf._site_coefficients(e, q, coeff)
        for old in range(self.cl.N):
            expected = coeff[self.cl.where(old)[0]] * np.exp(1j*np.dot(q, self.cl.position(old)))
            self.assertAlmostEqual(got[e._new[old]], expected)

    def test_flip_momentum_by_explicit_projection(self):
        cl = lattices.LatticeCluster('square', (3, 0), (0, 2))
        q = (2*np.pi/3, 0.)
        k = q
        rng = np.random.default_rng(4)
        states = [s for s in range(1 << cl.N) if bin(s).count('1') == 3]
        def translate(v, dx, dy):
            out = np.zeros_like(v)
            for s in range(1 << cl.N):
                t = sum(((s >> a) & 1) << cl.site(cl.where(a)[0], cl.where(a)[1]+dx, cl.where(a)[2]+dy)
                        for a in range(cl.N))
                out[t] = v[s]
            return out
        vec = np.zeros(1 << cl.N, complex)
        vec[states] = rng.normal(size=len(states)) + 1j*rng.normal(size=len(states))
        psi = sum(np.exp(1j*(k[0]*x+k[1]*y))*translate(vec, x, y)
                  for x in range(cl.n1) for y in range(cl.m))
        for sign in (1, -1):
            out = np.zeros_like(psi)
            for s in states:
                for a in range(cl.N):
                    if ((s >> a) & 1) == (0 if sign == 1 else 1):
                        out[s ^ (1 << a)] += np.exp(1j*np.dot(q, cl.position(a)))*psi[s]
            self.assertGreater(np.linalg.norm(out), 1e-10)
            np.testing.assert_allclose(translate(out, 1, 0), np.exp(-1j*(k[0]+q[0]))*out, atol=1e-11)
            self.assertGreater(np.linalg.norm(translate(out, 1, 0)-np.exp(-1j*(k[0]-q[0]))*out)/np.linalg.norm(out), .1)

if __name__ == '__main__':
    unittest.main()
