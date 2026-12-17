"""Match real Gamma, flip-even orbit coordinates across SubEngine and QuSpin.

A normalized orbit column is fixed up to a sign by its smallest physical
bit string. Use a positive amplitude there, sort by that string, then seed
the common coordinates. This is an isometry even for short orbits.
"""
import ctypes as ct
import hashlib

import numpy as np

import edc


_ORBITS = r"""
#include <stdint.h>
int orbit_keys(int n, int m, int count, const int *order, const int *perm,
               const int *chi, const uint64_t *state, uint64_t *key, int *sign) {
    const uint64_t mask = (UINT64_C(1)<<n)-1;
    int bad = 0;
    #pragma omp parallel for reduction(|:bad)
    for (int i=0; i<count; ++i) {
        uint64_t best = UINT64_MAX;
        int phase = 0;
        for (int g=0; g<m; ++g) {
            uint64_t t=0;
            for (uint64_t s=state[i]; s; s&=s-1)
                t |= UINT64_C(1) << perm[g*n+order[__builtin_ctzll(s)]];
            if ((mask^t)<t) t ^= mask;
            if (t<best) { best=t; phase=chi[g]; }
            else if (t==best && phase!=chi[g]) bad=1;
        }
        key[i]=best; sign[i]=phase;
    }
    return bad;
}
"""


def coordinates(cl, irrep, states, order):
    n = cl.N
    p, c, _ = cl.group((0., 0.), irrep)
    chars = np.asarray(c)
    if not 0 < n < 64 or np.max(np.abs(chars.imag)) > 1e-12 or not np.allclose(abs(chars), 1):
        raise ValueError('requires real one-dimensional characters')
    p = np.ascontiguousarray(p, dtype=np.int32)
    c = np.ascontiguousarray(np.rint(chars.real), dtype=np.int32)
    order = np.ascontiguousarray(order, dtype=np.int32)
    states = np.ascontiguousarray(states, dtype=np.uint64)
    if (states.ndim != 1 or not 0 < states.size < 2**31 or np.any(states >> n)
            or order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n))
            or p.shape != (len(c), n) or not np.all(np.sort(p, axis=1) == np.arange(n))):
        raise ValueError('invalid representatives or permutations')
    keys = np.empty_like(states)
    signs = np.empty(len(states), np.int32)
    lib, _, _ = edc.compile_source(_ORBITS, 'orbit_keys')
    fn = lib.orbit_keys
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6
    if fn(n, len(c), len(keys), *(a.ctypes.data for a in (order, p, c, states, keys, signs))):
        raise ValueError('inconsistent stabilizer')
    idx = np.argsort(keys)
    if np.any(np.diff(keys[idx]) == 0):
        raise ValueError('duplicate physical orbit')
    return keys[idx], idx, signs[idx]


def matched(cl, irrep, states, order, seed, product, xp):
    keys, idx, signs = coordinates(cl, irrep, states, order)
    ref = np.random.default_rng(seed).standard_normal(len(keys))
    ref /= np.linalg.norm(ref)
    raw = np.empty_like(ref)
    raw[idx] = ref*signs
    v = xp.asarray(raw)
    hv = product(v)
    def recover(a):
        return (a if xp is np else a.get())[idx]*signs
    x, hx = recover(v), recover(hv)
    norm = float(np.linalg.norm(x))
    overlap = float(ref @ x)
    m1, m2 = float(x @ hx), float(hx @ hx)
    checked = bool(abs(norm-1) < 1e-12 and abs(overlap-1) < 1e-12 and
                   np.isfinite(m1) and np.isfinite(m2))
    digest = hashlib.sha256(keys.astype('<u8').tobytes() + x.astype('<f8').tobytes())
    return v, dict(norm=norm, overlap=overlap, moments=[m1, m2], checked=checked,
                   physical_sha256=digest.hexdigest(), negative_signs=int(np.count_nonzero(signs < 0)))


def compare_initial(a, b, tol=1e-10):
    """Pair gate. Individual acceptance alone never implies a matched comparison."""
    if a['case'] != b['case'] or any(r['config']['start'] != 'matched' for r in (a, b)):
        raise ValueError('incompatible sector or start protocol')
    x, y = a['initial'], b['initial']
    for z in (x, y):
        if (not z['checked'] or not abs(z['norm']-1) <= tol or not abs(z['overlap']-1) <= tol
                or len(z['moments']) != 2 or not np.isfinite(z['moments']).all()):
            raise ValueError('invalid normalized state or moments')
    if x['physical_sha256'] != y['physical_sha256']:
        raise ValueError('different orbit coordinates')
    err = np.abs(np.subtract(x['moments'], y['moments']))
    if not np.all(err <= tol):
        raise ValueError('initial spectral moments disagree')
    return err.tolist()
