"""Independent K12 spin-basis reference for both projected and accumulated actions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'explore'/'su2ed')]
from edc.ed.sub import SubEngine
from edc.hubbard.sym import lanczos, ground_state_vector
from su2ed_proto import KagomeSU2
from su2ed_symfast import SU2SymFast
from test_proto import full_h, coupled_states
from singlet_start import amplitudes, coupled_start, orbit_start, moments, exact_moments


def check(j2, device, capture=False):
    torus = ((2, 0), (0, 2))
    h = KagomeSU2(*torus)
    cl = h.cl
    H, states, ix = full_h(cl, 6)
    H = H.toarray()
    bits = (states[:, None] >> np.arange(12)) & 1
    for a, b in cl.bonds(2):
        flip = bits[:, a] != bits[:, b]
        H[np.diag_indices(len(states))] += j2*(.25 - .5*flip)
        H[flip, np.searchsorted(states, states[flip] ^ ((1 << a) + (1 << b)))] += .5*j2
    p, chars, _ = cl.group((0., 0.), 'X0')
    assert np.allclose(chars, 1.)
    dest = np.searchsorted(states, bits @ (1 << np.asarray(p)).T)
    spin2 = (bits @ bits.T == 5) + 6.*np.eye(len(states))
    u = SubEngine(cl.heisenberg(1., j2), 6, cl, (0., 0.), 'X0', 1,
                  device=device, stored=True, store_states=True)
    s = SU2SymFast(*torus, h.part.zero, 0, 'X0', part=h.part, backend=device,
                   profile=False, J2=j2, log=lambda *a: None)
    graph_error = s.capture_product() if capture else None
    xp = u.xp
    def host(v):
        return v if xp is np else v.get()
    reps = host((u.arrs if xp is np else u.dev)['ST']).astype(np.int64)
    row = np.searchsorted(states, ((reps[:, None] >> np.arange(12)) & 1) @ (1 << np.asarray(u._order)))
    cols = np.zeros((len(states), u.dim))
    cols[dest[row], np.arange(u.dim)[:, None]] = 1.
    cols += cols[::-1].copy()
    cols /= np.linalg.norm(cols, axis=0)
    np.testing.assert_allclose(cols.T @ cols, np.eye(u.dim), atol=1e-12)
    apply_spin = u.spin_squared_operator()
    for col in np.eye(u.dim):
        src = xp.asarray(col)
        dst = src.copy()
        apply_spin(src, dst, accumulate=True)
        np.testing.assert_allclose(cols @ host(dst-src), spin2 @ (cols @ col),
                                   rtol=0., atol=1e-12)
    w, V = np.linalg.eigh(cols.T @ spin2 @ cols)
    Q = cols @ V[:, abs(w) < 1e-10]
    assert Q.shape[1] == 6
    ref = np.linalg.eigvalsh(Q.T @ H @ Q)[0]
    physical = amplitudes(4)[tuple(bits.reshape(-1, 3, 4).sum(axis=2).T)]
    v, z = orbit_start(u, 4), coupled_start(s, 4)
    # Undo the three adapted part bases. expand writes only representatives
    # with weights sqrt(orbit size)/|G|. Summing their little-group images
    # restores the physical vector, since cols @ cols.T is the X0 projector.
    phi = coupled_states(h, states, ix)
    for lab, shape, off in h.blocks:
        rotation = np.ones((1, 1))
        for part, (twice_spin, k) in enumerate(lab[:3]):
            sl = h.part.kslice[twice_spin][k]
            rotation = np.kron(rotation, s.AB.W[part][twice_spin][sl, sl])
        block = slice(off, off+int(np.prod(shape)))
        phi[:, block] = phi[:, block] @ rotation

    def lift(x):
        w = np.zeros(h.dim)
        s.B.expand(np.ascontiguousarray(host(x)), w)
        return len(s.little) * (cols @ (cols.T @ (phi @ w)))

    su_start = lift(z)
    overlap = float(abs(np.vdot(su_start, cols @ host(v))))
    np.testing.assert_allclose(abs(physical @ cols @ host(v)), 1., atol=1e-12, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(su_start), 1., atol=1e-12, rtol=0.)
    np.testing.assert_allclose(overlap, 1., atol=1e-12, rtol=0.)
    np.testing.assert_allclose(spin2 @ physical, 0., atol=1e-12)
    out = dict(device=device, J2=j2, reference=ref, overlap=overlap, graph_error=graph_error)
    for name, engine, start in [('u', u, v), ('s', s, z)]:
        mu = moments(engine, start)
        np.testing.assert_allclose(mu[1:], list(map(float, exact_moments(4, j2))), rtol=0., atol=1e-10)
        y = start.copy()
        engine.matvec(start, y, accumulate=True)
        expand = lift if name == 's' else lambda x: cols @ host(x)
        np.testing.assert_allclose(expand(y-start), H @ expand(start), rtol=0., atol=1e-11)
        np.testing.assert_allclose(mu, [1., physical @ H @ physical, np.linalg.norm(H @ physical)**2],
                                   rtol=0., atol=1e-10)
        trace = []
        E, k, _ = lanczos(engine, small=0, v0=start, stable=1, residual_atol=1e-9,
                          iteration_times=trace, maxit=60)
        x, _, _ = ground_state_vector(engine, refine=0)
        engine.matvec(x, y)
        residual = float(xp.linalg.norm(y-E*x))
        leak = (np.linalg.norm(spin2 @ cols @ host(x)) if name == 'u'
                else float(xp.linalg.norm(engine.symmetric(x)-x)))
        state = expand(x)
        spin_error = float(np.linalg.norm(spin2 @ state))
        full_residual = float(np.linalg.norm(H @ state-E*state))
        assert abs(np.linalg.norm(state)-1.) < 1e-10 and max(spin_error, full_residual) <= 1e-8
        out[name] = dict(E=E, steps=k, moments=mu, residual=residual, leakage=leak,
                         physical_residual=full_residual, spin_error=spin_error)
        assert k == len(trace) and residual <= 1e-8 and leak <= 1e-8 and abs(E-ref) <= 1e-9, out
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['gpu', 'cpu'], default='cpu')
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    for coupling in (0., .05):
        print(json.dumps(check(coupling, args.device, args.capture)))
