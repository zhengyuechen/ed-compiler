"""CPU checks for the hybrid-space cylinder. Run on the CPU test host."""
import itertools
from types import SimpleNamespace

import numpy as np

from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg.hybrid import HybridHubbardCylinder
from edc.qcdmrg import obs
from edc.qcdmrg.lattice import RealSpaceHubbardModel
from test_qcdmrg_lattice import kron_model, kron_sparse, mpo_sparse, kron_to_chain_sign
from test_qcdmrg_tiny import Fock, spin_terms


def test_determinants():
    model = HybridHubbardCylinder(2, 3, U=1.0)
    for nu in range(model.K+1):
        for nd in range(model.K+1):
            reachable = {(sum(u)+sum(d)) % model.Ly
                         for u in itertools.combinations(model.kp, nu)
                         for d in itertools.combinations(model.kp, nd)}
            for q in range(model.Ly):
                if q not in reachable:
                    try:
                        model.neel(nu, nd, q)
                    except ValueError:
                        continue
                    raise AssertionError(('empty sector accepted', nu, nd, q))
                for up, down in model.neel(nu, nd, q):
                    assert len(up) == nu and len(down) == nd
                    assert len(set(up)) == nu and len(set(down)) == nd
                    assert int(sum(model.kp[up])+sum(model.kp[down])) % model.Ly == q
                eng = QCDMRG(model, nu, nd, q, order='snake')
                eng.init_determinants(model.neel(nu, nd, q))


def test_determinants_geometries():
    for lx, ly in ((2, 4), (2, 6), (3, 4)):
        model = HybridHubbardCylinder(lx, ly, U=2.0)
        for nu, nd in ((0, 0), (model.K, model.K), (1, 0), (1, 1),
                       (model.K-1, model.K-1), (model.K, model.K-1)):
            up_q = {sum(c) % ly for c in itertools.combinations(model.kp, nu)}
            dn_q = {sum(c) % ly for c in itertools.combinations(model.kp, nd)}
            reachable = {(a+b) % ly for a in up_q for b in dn_q}
            for q in range(ly):
                if q not in reachable:
                    try:
                        model.neel(nu, nd, q)
                    except ValueError:
                        continue
                    raise AssertionError(('empty sector accepted', lx, ly, nu, nd, q))
                dets = model.neel(nu, nd, q)
                eng = QCDMRG(model, nu, nd, q, order='snake')
                eng.init_determinants(dets)


def test_neel_single_open_shell():
    model = HybridHubbardCylinder(2, 4, U=6.0, theta_y=0.37*np.pi)
    dets = model.neel(1, 1, 1)
    assert len(dets) == 1, ('open-shell neel must return one determinant', dets)
    assert dets[0][0] != dets[0][1]


def test_host_axpy():
    lay = SimpleNamespace(off=np.array([0, 2], dtype=np.int64))
    a = SimpleNamespace(lay=lay, data=np.array([1.0, 2.0, 3.0]))
    b = SimpleNamespace(lay=lay, data=np.array([4.0, 5.0, 6.0]))
    obs._Host(None).axpy(a, b, 0.5)
    assert np.array_equal(a.data, np.array([3.0, 4.5, 6.0]))


def test_bulk_channels():
    for ly, expected in ((4, [18, 24, 30, 24]), (6, [26, 32, 44, 44, 44, 32])):
        for tpp in (0.0, 0.1):
            model = HybridHubbardCylinder(6, ly, t=1.0, tp=-0.25, tpp=tpp, U=8.0, theta_y=0.37*np.pi)
            mpo = model.build_mpo('col')
            bulk = mpo.DW[3*ly:4*ly]
            assert bulk == [n+(4*ly if tpp else 0) for n in expected], (ly, tpp, bulk)
            for c in range(1, model.K):
                assert np.all(mpo.adj[c] >= 0)
    try:
        model.build_mpo(rdm=True)
    except NotImplementedError:
        pass
    else:
        raise AssertionError('rdm=True must be unsupported')


def test_small_sector_spectra():
    """G5 and a small G6 anchor: exact sector spectra and real-space ED."""
    lx, ly, nu, nd = 2, 3, 1, 1
    up = np.array([1 << i for i in range(lx*ly)], dtype=np.int64)
    dn = up.copy()
    params = dict(t=1.0, tp=-0.21, U=3.0, eps_col=[0.1, -0.07])

    def spectra(theta):
        model = HybridHubbardCylinder(lx, ly, theta_y=theta, **params)
        order = model.orbital_order('col')
        H = mpo_sparse(model.build_mpo(order), order, up, dn, model.K).toarray()
        labels = np.array([(i+j) % ly for i in range(model.K) for j in range(model.K)])
        return [np.linalg.eigvalsh(H[np.ix_(labels == q, labels == q)]) for q in range(ly)]

    theta = 0.37*np.pi
    ref, flow, reflect = spectra(theta), spectra(theta+2*np.pi), spectra(-theta)
    for q in range(ly):
        assert np.allclose(ref[q], flow[(q+nu+nd) % ly], atol=1e-10, rtol=0)
        assert np.allclose(ref[q], reflect[(-q) % ly], atol=1e-10, rtol=0)
        model = HybridHubbardCylinder(lx, ly, theta_y=theta, **params)
        eng = QCDMRG(model, nu, nd, q, order='col', seed=3, svd_floor=1e-13)
        eng.init_determinants(model.neel(nu, nd, q), mix=1e-2, M=8)
        energy = eng.run([(32, 8, 0.0)], etol=1e-13, tol=1e-13)
        assert abs(energy-ref[q][0]) < 1e-10
    for angle in (0.0, np.pi):
        real = RealSpaceHubbardModel(lx, ly, t=params['t'], tp=params['tp'], U=params['U'],
                                     theta_y=angle, eps=np.repeat(params['eps_col'], ly))
        H, _, _ = kron_sparse(kron_model(real), nu, nd)
        exact = np.linalg.eigvalsh(H.toarray())[0]
        assert abs(min(s[0] for s in spectra(angle))-exact) < 1e-10


def test_s2_mpo():
    model = HybridHubbardCylinder(2, 3, t=1.0, tp=-0.21, U=3.0, theta_y=0.37*np.pi)
    order = model.orbital_order('snake')
    up = np.array([1 << i for i in range(model.K)], dtype=np.int64)
    dn = up.copy()
    H = mpo_sparse(model.build_mpo(order), order, up, dn, model.K).toarray()
    Hs = mpo_sparse(model.build_mpo(order, s2=0.3), order, up, dn, model.K).toarray()
    U, D = np.repeat(up, len(dn)), np.tile(dn, len(up))
    bits = np.zeros(len(U), dtype=np.int64)
    for i in range(model.K):
        bits |= ((U >> i) & 1) << (2*i)
        bits |= ((D >> i) & 1) << (2*i+1)
    ref = Fock(bits).op(spin_terms(model.K)).toarray()
    signs = kron_to_chain_sign(U, D, np.arange(model.K), model.K)
    ref *= signs[:, None]*signs[None, :]
    assert np.max(np.abs(Hs-H-0.3*ref)) < 1e-12


def test_pair_reconstruction_determinant():
    """Independent Fourier expansion of real-space pairs in a product state."""
    lx, ly = 2, 3
    model = HybridHubbardCylinder(lx, ly, U=2.0, theta_y=0.37*np.pi)
    eng = QCDMRG(model, 1, 1, 0, order='col')
    eng.init_determinants([([0], [ly])])
    bonds = [(0, 'x'), (0, 'y')]
    got = obs.hybrid_pair_real(eng, bonds, gauge='uniform')
    bits = np.array([(1 << (2*u)) | (1 << (2*d+1)) for u in range(model.K) for d in range(model.K)], dtype=np.int64)
    fock = Fock(bits)
    state = (1 << 0) | (1 << (2*ly+1))
    idx = int(fock.index(np.array([state]))[0])

    def creation(bond, y):
        x, direction = bond
        z = x+1 if direction == 'x' else x
        yy = y if direction == 'x' else (y+1) % ly
        terms = []
        for m in range(ly):
            for n in range(ly):
                phase = np.exp(-2j*np.pi*(m*y+n*yy)/ly)/(ly*np.sqrt(2))
                for spin, sign in ((0, 1), (1, -1)):
                    terms.append((phase*sign, [(2*(x*ly+m)+spin, True),
                                               (2*(z*ly+n)+1-spin, True)]))
        return terms

    for i, a in enumerate(bonds):
        for ya in range(ly):
            left = creation(a, ya)
            for j, b in enumerate(bonds):
                for yb in range(ly):
                    right = creation(b, yb)
                    terms = [(ca*cb.conjugate(), oa+[(m, not d) for m, d in reversed(ob)])
                             for ca, oa in left for cb, ob in right]
                    expected = fock.op(terms)[idx, idx]
                    assert abs(got[i, ya, j, yb]-expected) < 1e-10
    seam = obs.hybrid_pair_real(eng, bonds, gauge='seam')
    for i, (_, a) in enumerate(bonds):
        for ya in range(ly):
            for j, (_, b) in enumerate(bonds):
                for yb in range(ly):
                    suma = 2*ya if a == 'x' else ya+(ya+1) % ly
                    sumb = 2*yb if b == 'x' else yb+(yb+1) % ly
                    phase = np.exp(1j*model.theta_y*(suma-sumb)/ly)
                    assert abs(seam[i, ya, j, yb]-phase*got[i, ya, j, yb]) < 1e-12


def test_pair_column_sum():
    ly = 3
    model = HybridHubbardCylinder(4, ly, U=2.0)
    eng = QCDMRG(model, 1, 1, 0, order='col')
    eng.init_determinants([([0], [ly]), ([2*ly], [3*ly]), ([0], [0]), ([3*ly], [3*ly])])
    bonds = [(0, 'x'), (2, 'x'), (0, 'y'), (3, 'y')]
    got = obs.hybrid_pair_matrix(eng, bonds)
    def expanded(x, direction, q):
        if direction == 'x':
            return [(sign/np.sqrt(2*ly), ((x*ly+m, s, True), ((x+1)*ly+(q-m)%ly, 1-s, True)))
                    for m in range(ly) for s, sign in ((0, 1), (1, -1))]
        return [(np.sqrt(2/ly)*np.cos(np.pi*(2*m-q)/ly),
                 ((x*ly+m, 0, True), (x*ly+(q-m)%ly, 1, True))) for m in range(ly)]

    for i, (x, da) in enumerate(bonds):
        for j, (z, db) in enumerate(bonds):
            for q in range(ly):
                terms = [(ca*cb, left+tuple((p, s, not d) for p, s, d in reversed(right)))
                         for ca, left in expanded(x, da, q) for cb, right in expanded(z, db, q)]
                phase = np.exp(-1j*np.pi*q/ly*((da == 'y')-(db == 'y')))
                expected = phase*sum(obs.evaluate(eng, terms))
                assert abs(got[i, j, q]-expected) < 1e-10, (i, j, q, got[i, j, q], expected)


def test_real_space_correlations_determinant():
    ly = 3
    model = HybridHubbardCylinder(2, ly, U=2.0, theta_y=0.37*np.pi)
    eng = QCDMRG(model, 1, 1, 0, order='col')
    eng.init_determinants([([0], [ly])])
    density, spin = obs.hybrid_column_corr(eng)
    real_density = obs.hybrid_corr_real(eng, density)
    real_spin = obs.hybrid_corr_real(eng, spin)
    assert np.max(np.abs(real_density[:ly, ly:]-1/ly**2)) < 1e-10
    assert np.max(np.abs(real_spin[:ly, ly:]+1/(4*ly**2))) < 1e-10


def test_real_space_ground_energy():
    lx, ly, nu, nd = 2, 4, 2, 1
    K = lx*ly
    up = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(K), nu)), dtype=np.int64)
    down = np.array([1 << i for i in range(K)], dtype=np.int64)
    labels = np.array([sum((i % ly)*(((int(u) >> i) & 1)+((int(d) >> i) & 1))
                           for i in range(K)) % ly for u in up for d in down])
    for theta in (0.0, np.pi):
        params = dict(t=1.0, tp=-0.25, tpp=0.1, U=6.0)
        real = RealSpaceHubbardModel(lx, ly, theta_y=theta, eps=np.repeat([0.07, -0.05], ly), **params)
        real_h, _, _ = kron_sparse(kron_model(real), nu, nd)
        target = np.linalg.eigvalsh(real_h.toarray())[0]
        model = HybridHubbardCylinder(lx, ly, theta_y=theta, eps_col=[0.07, -0.05], **params)
        order = model.orbital_order('col')
        h = mpo_sparse(model.build_mpo(order), order, up, down, K).toarray()
        energies = [np.linalg.eigvalsh(h[np.ix_(labels == q, labels == q)])[0] for q in range(ly)]
        assert abs(min(energies)-target) < 1e-10


def test_free_two_particle():
    """Compare two-particle sector minima with independent one-particle levels."""
    for lx, ly in ((4, 4), (3, 6)):
        for pbc in (False, True):
            for theta in (0.0, 0.25*np.pi, 0.37*np.pi, np.pi):
                model = HybridHubbardCylinder(lx, ly, t=1.0, tp=-0.25, tpp=0.08, U=0.0,
                                               theta_y=theta, pbc_x=pbc)
                levels = []
                for m in range(ly):
                    k = (2*np.pi*m-theta)/ly
                    H = np.eye(lx)*(-2*np.cos(k)-0.16*np.cos(2*k))
                    for x in range(lx):
                        for distance, hop in ((1, 1.0-0.5*np.cos(k)), (2, 0.08)):
                            z = x+distance
                            if z >= lx and not pbc:
                                continue
                            z %= lx
                            H[x, z] -= hop
                            H[z, x] -= hop
                    levels.append(np.linalg.eigvalsh(H))
                for q in range(ly):
                    best_m = min(range(ly), key=lambda m: levels[m][0]+levels[(q-m) % ly][0])
                    other_m = (q-best_m) % ly
                    expected = levels[best_m][0]+levels[other_m][0]
                    eng = QCDMRG(model, 1, 1, q, order='col', seed=3, svd_floor=1e-13)
                    # U=0 conserves each spin's momentum separately; seed the
                    # minimum one-body block rather than an arbitrary block.
                    dets = [([x*ly+best_m], [z*ly+other_m]) for x in range(lx) for z in range(lx)]
                    eng.init_determinants(dets)
                    energy = eng.run([(64, 3, 1e-4), (64, 16, 0.0)], etol=1e-13, tol=1e-13)
                    assert abs(energy-expected) < 1e-10, (lx, ly, pbc, theta, q, energy, expected)


def test_free_particle_and_pinning():
    theta, ly = 0.37*np.pi, 4
    model = HybridHubbardCylinder(2, ly, t=1.0, tp=-0.2, U=0.0,
                                   theta_y=theta, eps_col=[0.1, -0.2])
    for q in range(ly):
        eng = QCDMRG(model, 1, 0, q, order='col', seed=3)
        eng.init_determinants(model.neel(1, 0, q), mix=0.001, M=4)
        energy = eng.run([(16, 4, 0.0)], etol=1e-13, tol=1e-13)
        k = (2*np.pi*q-theta)/ly
        eps = -2*np.cos(k)
        hop = -(1.0-0.4*np.cos(k))
        expected = np.linalg.eigvalsh([[eps+0.1, hop], [hop, eps-0.2]])[0]
        assert abs(energy-expected) < 1e-10
        density = obs.density(eng)
        assert abs(density.sum()-1.0) < 1e-10
        green = obs.hybrid_green(eng)
        assert np.allclose(green[:, :, :, np.arange(ly) != q], 0, atol=1e-12)
        assert np.allclose(obs.hybrid_green_real(eng, green).diagonal(axis1=1, axis2=2).sum(), 1.0, atol=1e-10)
        def free_energy(th):
            wave = (2*np.pi*q-th)/ly
            ep = -2*np.cos(wave)
            v = -(1.0-0.4*np.cos(wave))
            return np.linalg.eigvalsh([[ep+0.1, v], [v, ep-0.2]])[0]
        delta = 1e-5
        _, current = obs.hybrid_kinetic_current(eng, green)
        assert abs(current-(free_energy(theta+delta)-free_energy(theta-delta))/(2*delta)) < 1e-7
        if q == 0:
            pair = obs.hybrid_pair_matrix(eng, [(0, 'x'), (0, 'y')])
            assert np.max(np.abs(pair)) < 1e-12
            corr, _ = obs.hybrid_column_corr(eng)
            for transfer in range(ly):
                terms = []
                for a in range(ly):
                    for b in range(ly):
                        for s in (0, 1):
                            for t in (0, 1):
                                terms.append((1.0, (((a+transfer) % ly, s, True), (a, s, False),
                                                    (ly+(b-transfer) % ly, t, True), (ly+b, t, False))))
                assert abs(corr[0, 1, transfer]-sum(obs.evaluate(eng, terms))) < 1e-10
    pinned = eng.energy()                                      # caches the H MPO of the pinned model
    model.eps_col = None
    assert model.neel(1, 0, ly-1)
    eng.set_penalty(eng.penalty)
    unpinned = float(eng.expect(eng._build_mpo(h=1.0))[0])
    assert abs(unpinned-pinned) > 1e-3                         # the field energy of this state is not small
    assert abs(eng.energy()-unpinned) < 1e-12                  # set_penalty dropped the cached H MPO
    fresh = model.build_mpo(eng.order)
    for a, b in zip(eng.mpo.W, fresh.W):
        for name in ('a', 'b', 'so', 'si', 'val'):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    other = QCDMRG(model, 1, 0, ly-1, order='col', seed=3)
    other.bonds = list(eng.bonds)
    other.lays = list(eng.lays)
    other.T = [t.copy() for t in eng.T]
    other.center = eng.center
    e1, _, _ = eng.sweep(16, tol=1e-13)
    e2, _, _ = other.sweep(16, tol=1e-13)
    assert abs(e1-e2) < 1e-10


def diagnose_g5_spin_trajectory():
    """Record the three requested starts and spin-resolved sweep trajectories."""
    lx, ly, nu, nd, q = 2, 6, 1, 1, 4
    model = HybridHubbardCylinder(lx, ly, t=1.0, tp=-0.25, tpp=0.1, U=6.0,
                                   theta_y=0.37*np.pi, eps_col=[-0.07, 0.08])
    dets = [(a, b) for a in itertools.combinations(range(model.K), nu)
            for b in itertools.combinations(range(model.K), nd)
            if (sum(model.kp[list(a)])+sum(model.kp[list(b)])) % ly == q]
    controls = (('mix', 0.1, ((3, 1e-4), (20, 0.0))),
                ('alpha', 0.0, ((10, 1e-3), (10, 1e-4), (20, 0.0))),
                ('both', 0.1, ((10, 1e-3), (10, 1e-4), (20, 0.0))))
    for group, mix, schedule in controls:
        for seed in (101, 103, 107):
            eng = QCDMRG(model, nu, nd, q, order='col', seed=seed, svd_floor=1e-13)
            coeff = np.random.default_rng(seed).standard_normal(len(dets))
            eng.init_determinants(dets, coeffs=coeff, mix=mix, M=4)
            print('initial', group, seed, 'energy', eng.energy(), 'S2', eng.s2(), flush=True)
            step = 0
            for count, alpha in schedule:
                for _ in range(count):
                    energy, disc, _ = eng.sweep(128, alpha=alpha, tol=1e-13)
                    print('sweep', group, seed, step, 'alpha', alpha, 'energy', energy,
                          'S2', eng.s2(), 'disc', disc, 'residual', eng._res, flush=True)
                    step += 1


def diagnose_g5_noise(references):
    """Compare noise-assisted sweeps against independent ED singlet energies."""
    cases = (('2x6_base', 2, 6, 0.37*np.pi, 4),
             ('2x4_base', 2, 4, 0.37*np.pi, 2),
             ('2x4_reflect', 2, 4, -0.37*np.pi, 2))
    failures = []
    for label, lx, ly, theta, q in cases:
        model = HybridHubbardCylinder(lx, ly, t=1.0, tp=-0.25, tpp=0.1, U=6.0,
                                       theta_y=theta, eps_col=[-0.07, 0.08])
        dets = [((u,), (d,)) for u in range(model.K) for d in range(model.K)
                if (int(model.kp[u])+int(model.kp[d])) % ly == q]
        for seed in (101, 103, 107):
            eng = QCDMRG(model, 1, 1, q, order='col', seed=seed, svd_floor=1e-13)
            coeffs = np.random.default_rng(seed).standard_normal(len(dets))
            eng.init_determinants(dets, coeffs=coeffs)
            print('initial', label, seed, 'E', eng.energy(), 'S2', eng.s2(), flush=True)
            step = 0
            for count, alpha, noise in ((4, 1e-4, 1e-4), (4, 1e-5, 1e-6), (20, 0.0, 0.0)):
                for _ in range(count):
                    energy, disc, _ = eng.sweep(128, alpha=alpha, noise=noise, tol=1e-13)
                    print('sweep', label, seed, step, 'alpha', alpha, 'noise', noise, 'E', energy,
                          'S2', eng.s2(), 'disc', disc, flush=True)
                    step += 1
            energy, spin = eng.energy(), eng.s2()
            error = abs(energy-references[label])
            ok = error <= 1e-10 and spin <= 1e-8
            print('RESULT', label, seed, 'E', energy, 'ED', references[label], 'error', error,
                  'S2', spin, 'PASS' if ok else 'FAIL', flush=True)
            if not ok:
                failures.append((label, seed, error, spin))
    assert not failures, failures


def diagnose_neel_penalty(reference):
    """Exercise the single open-shell neel determinant with a spin penalty."""
    model = HybridHubbardCylinder(2, 4, t=1.0, tp=-0.25, tpp=0.1, U=-6.0,
                                   theta_y=0.37*np.pi, eps_col=[-0.07, 0.08])
    dets = model.neel(1, 1, 1)
    assert len(dets) == 1 and dets[0][0] != dets[0][1]
    failures = []
    for seed in (101, 103, 107):
        eng = QCDMRG(model, 1, 1, 1, order='col', seed=seed, svd_floor=1e-13)
        eng.init_determinants(dets)
        eng.set_penalty(0.1)
        print('neel initial', seed, 'dets', dets, 'E', eng.energy(), 'S2', eng.s2(), flush=True)
        step = 0
        for count, alpha, noise in ((4, 1e-4, 0.0), (4, 1e-5, 0.0), (20, 0.0, 0.0)):
            for _ in range(count):
                energy, disc, _ = eng.sweep(128, alpha=alpha, noise=noise, tol=1e-13)
                print('neel sweep', seed, step, 'alpha', alpha, 'noise', noise,
                      'E', energy, 'S2', eng.s2(), 'disc', disc, flush=True)
                step += 1
        energy, spin = eng.energy(), eng.s2()
        error = abs(energy-reference)
        ok = error <= 1e-10 and spin <= 1e-8
        print('NEEL RESULT', seed, 'E', energy, 'ED', reference, 'error', error,
              'S2', spin, 'PASS' if ok else 'FAIL', flush=True)
        if not ok:
            failures.append((seed, error, spin))
    assert not failures, failures


def diagnose_g5_penalty(reference):
    """Diagnose the failed 2x6 noise gate with a fixed S² penalty."""
    lx, ly, q = 2, 6, 4
    model = HybridHubbardCylinder(lx, ly, t=1.0, tp=-0.25, tpp=0.1, U=6.0,
                                   theta_y=0.37*np.pi, eps_col=[-0.07, 0.08])
    dets = [((u,), (d,)) for u in range(model.K) for d in range(model.K)
            if (int(model.kp[u])+int(model.kp[d])) % ly == q]
    failures = []
    for seed in (101, 103, 107):
        eng = QCDMRG(model, 1, 1, q, order='col', seed=seed, svd_floor=1e-13)
        eng.init_determinants(dets, coeffs=np.random.default_rng(seed).standard_normal(len(dets)))
        eng.set_penalty(0.1)
        print('penalty initial', seed, 'H', eng.energy(), 'S2', eng.s2(), flush=True)
        step = 0
        for count, alpha in ((4, 1e-4), (4, 1e-5), (20, 0.0)):
            for _ in range(count):
                epen, disc, _ = eng.sweep(128, alpha=alpha, noise=0.0, tol=1e-13)
                print('penalty sweep', seed, step, 'alpha', alpha, 'Epen', epen,
                      'H', eng.energy(), 'S2', eng.s2(), 'disc', disc, flush=True)
                step += 1
        energy, spin = eng.energy(), eng.s2()
        error = abs(energy-reference)
        ok = error <= 1e-10 and spin <= 1e-8
        print('PENALTY RESULT', seed, 'H', energy, 'ED', reference, 'error', error,
              'S2', spin, 'PASS' if ok else 'FAIL', flush=True)
        if not ok:
            failures.append((seed, error, spin))
    assert not failures, failures


if __name__ == '__main__':
    test_determinants()
    test_determinants_geometries()
    test_neel_single_open_shell()
    test_host_axpy()
    test_bulk_channels()
    test_small_sector_spectra()
    test_s2_mpo()
    test_pair_reconstruction_determinant()
    test_pair_column_sum()
    test_real_space_correlations_determinant()
    test_real_space_ground_energy()
    test_free_two_particle()
    test_free_particle_and_pinning()
    print('hybrid partial CPU checks: PASS')
