"""Preflight spin sectors, single-device tables and explicit vector traffic."""
import ctypes
import operator
from dataclasses import dataclass
from typing import Optional

import numpy as np

import edc


@dataclass(frozen=True)
class Krylov:
    """Named vector payload and product count at a given successful stop."""
    retained: bool
    applications: int
    peak_vector_bytes: int


@dataclass(frozen=True)
class Storage:
    """Array payload only. None for an unsupported single-device representation."""
    rows: int
    entries: int
    entry_bytes: Optional[int]
    payload_bytes: Optional[int]
    active_bonds: int
    vector_bytes: int

    def verified_krylov(self, steps, keep=0):
        """FP64 lanczos with explicit v0, capped keep and no refinement.

        Assume a successful iterative stop, ground_state_vector(refine=0)
        and one extra check computing norm(Hx - E*x) out of place. Excludes
        engine, allocator and library workspaces. The step count is an input.
        """
        m = operator.index(steps)
        cap = m if keep is True else operator.index(keep)
        if m < 1 or cap < 0:
            raise ValueError('invalid step count or retention cap')
        # At reconstruction v0, v, u, psi coexist. On overflow the saved
        # vectors were dropped before psi was formed. Verification needs
        # v0, x, Hx, E*x and the difference at once.
        kept = m <= cap
        vectors = max(5, m+4 if kept else cap+3)
        return Krylov(kept, m+2 if kept else 2*m+1, vectors*self.vector_bytes)

    def peer_receives(self, devices):
        """Explicit peer-copy bytes per card for one FP64 ring or replicated product.

        Does not include local copies, remote loads of unstored rows, reductions,
        protocol overhead or other communication. Unreplicated direct reads
        without the ring have no bulk-copy schedule and are outside this model.
        """
        p = operator.index(devices)
        if not 1 <= p <= 4:
            raise ValueError('expected one to four devices')
        cuts = [self.rows*i//p for i in range(p+1)]
        item = self.vector_bytes // self.rows if self.rows else 0
        return tuple(self.vector_bytes - (b-a)*item for a, b in zip(cuts, cuts[1:]))

    def prefix_bounds(self, budget_bytes):
        """Bound rows retained by build_stored(partial=True), ignoring workspace.

        Each row costs between 18 and 18 + width*active_bonds bytes. Apply
        these inequalities to both the stored prefix and its omitted tail.
        """
        budget = operator.index(budget_bytes)
        if budget < 0:
            raise ValueError('negative table budget')
        if self.payload_bytes is None:
            return 0, 0
        if budget >= self.payload_bytes:
            return self.rows, self.rows
        width, n = self.entry_bytes, self.rows
        largest = 18 + width*self.active_bonds
        missing = self.payload_bytes - budget
        available = 18*n + width*self.entries - missing
        lo = max(0, available//largest, (available-width*self.entries)//18)
        hi = max(0, min(available//18, n - (missing+largest-1)//largest))
        return tuple(k if 20*k >= n else 0 for k in (lo, hi))


# Weighted Burnside count. Each allowed flip emits one entry, even if several
# flips have the same destination. Rejected destinations need a correction.
# n <= 64 and group order <= 2^31 - 1. Even the unnormalized weighted sum is
# below 2^64 * 2^11 * 2^31. No floating point arithmetic enters these counts.
_COUNT = r"""
#include <stdint.h>
typedef unsigned __int128 wide;
int count_table(int n, int up, int ng, int flip, const int *perm, const unsigned char *nontrivial,
                const unsigned char *active, uint64_t *out) {
    wide dim = 0, entries = 0;
    wide fixed[65] = {0}, degree[65] = {0};
    int bad[65] = {0}, cyclic = 0, excluded = 0;
    for (int g = 0; g < ng; g++, perm += n) {
        int id[64] = {0}, pos[64], len[65], nc = 0, even = 1;
        wide poly[65] = {1};
        for (int i = 0; i < n; i++) if (!id[i]) {
            int d = 0;
            ++nc;
            for (int j = i; !id[j]; j = perm[j]) {
                id[j] = nc;
                pos[j] = d++;
            }
            len[nc] = d;
            if (d % 2) even = 0;
            for (int k = up; k >= d; k--) poly[k] += poly[k-d];
        }
        // A complemented fixed state alternates around every cycle.
        wide alt = flip && even ? ((wide)1 << nc) : 0;
        if (nontrivial[g] && (poly[up] || alt)) excluded = 1;
        wide before = entries;
        dim += poly[up] + alt;
        for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
            if (active[n*i+j] != active[n*perm[i]+perm[j]]) return 1;
            if (!active[n*i+j]) continue;
            if (id[i] == id[j]) {
                if ((pos[i]^pos[j]) & 1) entries += alt;
                continue;
            }
            entries += alt/2;
            // Remove both cycle factors, then select exactly one occupied cycle.
            int a = len[id[i]], b = len[id[j]];
            wide q[65];
            for (int k = 0; k <= up; k++) {
                q[k] = poly[k];
                if (k >= a) q[k] -= q[k-a];
                if (k >= b) q[k] -= q[k-b];
                if (k >= a+b) q[k] -= q[k-a-b];
            }
            if (up >= a) entries += q[up-a];
            if (up >= b) entries += q[up-b];
        }
        // Under a valid group action an element consisting entirely of
        // ng-cycles generates the group and all site stabilizers are trivial.
        int s = len[1], uniform = 1;
        for (int j = 2; j <= nc; j++) if (len[j] != s) uniform = 0;
        if (uniform && s == ng) cyclic = 1;
        // In this case every element of order s generates the unique
        // subgroup of order s. Its fixed set and character test are identical.
        fixed[s] = poly[up];
        degree[s] = entries-before;
        bad[s] = nontrivial[g];
    }
    wide order = (wide)ng*(1+flip);
    if (excluded) {
        if (flip || !cyclic) return 3;
        // Invert over divisors to group states by EXACT stabilizer size.
        // A single exchange cannot join two periodic configurations for
        // a free cyclic site action. Thus every edge into a forbidden state
        // starts in an orbit of full size ng. See GUIDE for the proof.
        dim = entries = 0;
        wide lost = 0;
        for (int s = ng; s >= 1; s--) if (ng % s == 0) {
            for (int t = 2*s; t <= ng; t += s) if (ng % t == 0) {
                if (fixed[t] > fixed[s] || degree[t] > degree[s]) return 2;
                fixed[s] -= fixed[t];
                degree[s] -= degree[t];
            }
            if (bad[s]) lost += degree[s];
            else {
                dim += s*fixed[s];
                entries += s*degree[s];
            }
        }
        if (lost > entries) return 2;
        entries -= lost;
    }
    if (dim % order || entries % order) return 2;
    out[0] = (uint64_t)(dim/order);
    out[1] = (uint64_t)(entries/order);
    out[2] = (uint64_t)((entries/order) >> 64);
    return 0;
}
"""


def full_storage(model, nup, cl, k, irrep, flip=0, *, fmt='auto'):
    """Exact size of SubEngine.build_stored for supported projections.

    Pass a valid model and symmetry group as for SubEngine, without point_ops.
    Spin inversion is optional and must have character +1. A nontrivial
    spatial character is supported when every stabilizer lies in its
    kernel, or for cyclic groups acting freely on sites without inversion.
    The latter can have forbidden configuration orbits. Costs polynomial
    work in sites and group size, without a matrix, basis or device allocation.
    The active exchange mask must be invariant. This does not validate other
    Hamiltonian symmetries or predict construction workspace or pool rounding.
    """
    n, up, flip = map(operator.index, (model.n, nup, flip))
    if not 1 <= n <= 64 or not 0 <= up <= n or flip not in (0, 1) or (flip and 2*up != n):
        raise ValueError('invalid size, magnetization or spin inversion')
    if fmt not in ('auto', 5, 6, 8):
        raise ValueError('invalid stored format')
    perms, chars, _ = cl.group(k, irrep)
    ng = len(perms)
    chars = np.asarray(chars, dtype=np.complex128)
    if not 0 < ng < 2**31 or chars.shape != (ng,) or not np.isfinite(chars).all():
        raise ValueError('invalid spatial characters')
    # Reciprocal-lattice representatives of Gamma can carry roundoff phases.
    nontrivial = np.ascontiguousarray(abs(chars-1) > 1e-12, dtype=np.uint8)
    perm = np.asarray(perms)
    if (perm.shape != (ng, n) or perm.dtype.kind not in 'iu'
            or not np.all(np.sort(perm, axis=1) == np.arange(n))):
        raise ValueError('invalid site permutations')
    perm = np.ascontiguousarray(perm, dtype=np.int32)
    active = np.zeros((n, n), dtype=np.uint8)
    keep = getattr(model, 'keep_zero', False)
    classes = set()
    for (i, j), (xy, zz) in model.bonds.items():
        if not 0 <= i < j < n or not np.isfinite(xy) or not np.isfinite(zz):
            raise ValueError('invalid two-site bond')
        if keep or xy or zz:
            classes.add(float(xy/2))
        if keep or xy:
            active[i, j] = active[j, i] = 1
    out = (ctypes.c_uint64 * 3)()
    lib, _, _ = edc.compile_source(_COUNT, 'orbit_count')
    status = lib.count_table(n, up, ng, flip, ctypes.c_void_p(perm.ctypes.data),
                             ctypes.c_void_p(nontrivial.ctypes.data), ctypes.c_void_p(active.ctypes.data), out)
    if status == 3:
        raise ValueError('character excludes some orbits')
    if status:
        raise ValueError('non-invariant exchange mask or inconsistent group')
    rows, entries = out[0], out[1] + (out[2] << 64)
    order = ng*(1+flip)
    bonds = int(active.sum())//2
    real = np.all(abs(chars.imag) < 1e-12)
    vector = (8 if real else 16)*rows
    unavailable = Storage(rows, entries, None, None, bonds, vector)
    if not 0 < rows < 2**32 or order >= 1024:
        return unavailable
    # Match the phase order and value type of SubEngine._stored_source().
    root = next((m for m in range(1, order+1) if order % m == 0 and
                 np.max(abs(chars**m-1)) < 1e-8), None)
    if root is None:
        raise ValueError('inconsistent character phases')
    codes = max(2 if real else 1, root)*len(classes)*sum(order % d == 0 for d in range(1, order+1))
    width = 5 if codes < 256 else 6 if codes < 65536 else 8
    if fmt != 'auto':
        if fmt < width:
            return unavailable
        width = fmt
    payload = 18*rows + width*entries + 8 + ((8 if real else 16)*codes if width < 8 else 0)
    return Storage(rows, entries, width, payload, bonds, vector)
