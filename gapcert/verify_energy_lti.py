#!/usr/bin/env python3
"""Exact integer verification of a kagome ground-state energy lower-bound certificate.

Standard library and numpy integer arrays ONLY; imports nothing from the solver and uses
no floating-point arithmetic in any step that the conclusion depends on.

    python gapcert/verify_energy_lti.py CERT.json [CERT2.json ...]

WHAT IS PROVED when this prints VERIFIED:
  Let H = sum_<ij> S_i . S_j (spin-1/2 nearest-neighbour Heisenberg) on any kagome torus
  on which the patch sites are distinct and invariant under the stated lattice symmetry
  ('C1': translations, 'C2': translations + inversion, 'D6': full hexagonal space group;
   all three hold in the thermodynamic limit, and 'C2' holds on every large enough torus).
  Then the ground-state energy per site satisfies
      e_0 = E_0 / N > num / den   (exact rational).

WHY:
  Let rho be the reduced density matrix on the patch of any ground state (or translation/
  symmetry-averaged ground state).  The certificate supplies:
    - exact integer weights w_t > 0 on closed triangles T_t in the patch with sum_t w_t / H_denom = 2/3,
      and each T_t mapped to T_0 by an allowed symmetry map of 'kind' (so tr(H_eff rho) = e_0);
    - exact integer multipliers mu_k on symmetry-induced operator equalities
      (P_{a,k} + P_{a,k}^T) - (P_{b,k} + P_{b,k}^T), each of which has expectation 0 in rho;
    - an exact integer scale Q > 0 and rational bound num / den.
  Rebuilding the exact integer matrix
      M = (den * Q) * (H_denom * 4 H_eff) - (4 * num * Q * H_denom) * I
          + (den * H_denom) * sum_k mu_k ((P_{a,k} + P_{a,k}^T) - (P_{b,k} + P_{b,k}^T))
  in every S_z sector:
    - If d <= 150, we prove M > 0 by exact fraction-free Bareiss elimination (all leading
      principal minors > 0 in Python arbitrary-precision ints).
    - If d > 150, the companion .npz file supplies an integer matrix L and integer scale S_L > 0,
      and we verify in exact integer arithmetic that R = S_L^2 * M - L @ L^T is strictly
      diagonally dominant with positive diagonal (hence R > 0 by Gershgorin, and M > 0).
  Hence tr(rho M) > 0, which rearranges to e_0 > num / den.
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import numpy as np


def is_site(p: int, q: int) -> bool:
    return not (p % 2 == 0 and q % 2 == 0)


def adjacent(a, b) -> bool:
    return (b[0] - a[0], b[1] - a[1]) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))


def d6_matrices():
    """All 12 integer 2x2 matrices of D6 acting on (p, q) in basis (a1/2, a2/2)."""
    C6 = np.array([[0, -1], [1, 1]], dtype=np.int64)
    S = np.array([[0, 1], [1, 0]], dtype=np.int64)
    mats = []
    cur = np.eye(2, dtype=np.int64)
    for _ in range(6):
        mats.append(cur.copy())
        mats.append((S @ cur).copy())
        cur = C6 @ cur
    # Verify all 12 distinct and preserve adjacency
    assert len({tuple(m.ravel().tolist()) for m in mats}) == 12
    return mats


def allowed_maps(pts, kind: str):
    """Partial maps patch -> patch of lattice symmetries."""
    where = {tuple(p): i for i, p in enumerate(pts)}
    if kind == "C1":
        mats = [np.eye(2, dtype=np.int64)]
    elif kind == "C2":
        mats = [np.eye(2, dtype=np.int64), -np.eye(2, dtype=np.int64)]
    elif kind == "D6":
        mats = d6_matrices()
    else:
        raise ValueError(f"Unknown symmetry kind: {kind}")

    maps = []
    seen = set()
    for R in mats:
        r00, r01 = int(R[0, 0]), int(R[0, 1])
        r10, r11 = int(R[1, 0]), int(R[1, 1])
        for m in range(-6, 7):
            for n in range(-6, 7):
                g = {}
                for i, (p, q) in enumerate(pts):
                    np_ = (r00 * p + r01 * q + 2 * m, r10 * p + r11 * q + 2 * n)
                    if np_ in where:
                        g[i] = where[np_]
                if len(g) >= 2:
                    key = tuple(sorted(g.items()))
                    if key not in seen:
                        seen.add(key)
                        maps.append(g)
    return maps


def check_patch(c):
    pts = [tuple(int(v) for v in p) for p in c["patch"]["pq"]]
    n = len(pts)
    assert len(set(pts)) == n and all(is_site(p, q) for p, q in pts), "invalid or duplicate lattice sites"
    want = {(i, j) for i in range(n) for j in range(i + 1, n) if adjacent(pts[i], pts[j])}
    got = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in c["patch"]["bonds"]}
    assert want == got, "bond list is not the kagome lattice restricted to the patch"
    return pts, n


def check_triangles_and_weights(c, pts, maps):
    """Verify every triangle in H_triangles is an actual 3-site kagome triangle, all are mapped
    to T_0 by an allowed symmetry map, and sum(weights) / H_denom == 2/3."""
    tris = [[int(x) for x in t] for t in c["H_triangles"]]
    wgts = [int(w) for w in c["H_weights"]]
    h_denom = int(c["H_denom"])
    assert len(tris) == len(wgts) and h_denom > 0
    assert all(w > 0 for w in wgts)
    assert Fraction(sum(wgts), h_denom) == Fraction(2, 3), "triangle weights do not sum to 2/3"

    for t in tris:
        assert len(t) == 3 and len(set(t)) == 3
        a, b, d = t
        assert adjacent(pts[a], pts[b]) and adjacent(pts[b], pts[d]) and adjacent(pts[a], pts[d]), "not a triangle"

    t0 = set(tris[0])
    for t in tris[1:]:
        ts = set(t)
        assert any(t0.issubset(g.keys()) and {g[i] for i in t0} == ts for g in maps), (
            f"triangle {t} not equivalent to T0 under symmetry {c['symmetry']}"
        )
    return tris, wgts, h_denom


def check_equality(d, n: int, maps) -> bool:
    pa = [int(x) for x in d["perm_a"]]
    pb = [int(x) for x in d["perm_b"]]
    assert sorted(pa) == list(range(n)) and sorted(pb) == list(range(n))
    supp = [i for i in range(n) if pa[i] != i]
    for g in maps:
        if all(i in g for i in supp):
            img = {g[i] for i in supp}
            if all(pb[g[i]] == g[pa[i]] for i in supp) and all(pb[j] == j for j in range(n) if j not in img):
                return True
    return False


def bareiss_positive_definite(M_list) -> bool:
    """Exact fraction-free Bareiss elimination in Python arbitrary-precision ints."""
    n = len(M_list)
    A = [[int(v) for v in row] for row in M_list]
    prev = 1
    for k in range(n):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - aik * A[k][j]) // prev
        prev = A[k][k]
    return True


def cholesky_sdd_positive_definite(M_int: np.ndarray, L_int: np.ndarray, scale_L: int) -> bool:
    """Exact integer proof that M_int > 0 via R = scale_L^2 * M_int - L_int @ L_int.T strictly diagonally dominant."""
    d = M_int.shape[0]
    assert L_int.shape == (d, d) and L_int.dtype == np.int64
    # int64 is used only when no intermediate can overflow: every entry of R is bounded by
    # b = d * max_L^2 + scale_L^2 * max_M, and every absolute row sum by d * b.
    max_L = int(np.max(np.abs(L_int)))
    max_M = int(np.max(np.abs(M_int)))
    b = d * max_L * max_L + (scale_L * scale_L) * max_M
    if (d + 1) * b < 4 * 10**18:
        R = (scale_L * scale_L) * M_int.astype(np.int64) - (L_int @ L_int.T)
        diag = np.diag(R)
        if not np.all(diag > 0):
            return False
        abs_row_sum = np.sum(np.abs(R), axis=1) - diag
        return bool(np.all(diag > abs_row_sum))
    else:
        # Exact Python arbitrary-precision ints fallback
        M_obj = M_int.astype(object)
        L_obj = L_int.astype(object)
        R = (int(scale_L) * int(scale_L)) * M_obj - (L_obj @ L_obj.T)
        for i in range(d):
            rii = int(R[i, i])
            if rii <= 0:
                return False
            off = sum(abs(int(R[i, j])) for j in range(d) if j != i)
            if rii <= off:
                return False
        return True


def verify(path: str, log=print) -> bool:
    with open(path) as f:
        c = json.load(f)
    kind = c["symmetry"]
    num, den = int(c["bound"][0]), int(c["bound"][1])
    Q = int(c["Q"])
    assert den > 0 and Q > 0 and kind in ("C1", "C2", "D6")

    pts, n = check_patch(c)
    maps = allowed_maps(pts, kind)
    tris, wgts, h_denom = check_triangles_and_weights(c, pts, maps)
    for eq in c["equalities"]:
        assert check_equality(eq, n, maps), f"equality {eq} is not induced by symmetry {kind}"

    # Optional Cholesky factor archive for n > 9
    chol_data = None
    if "cholesky_file" in c and c["cholesky_file"]:
        cpath = c["cholesky_file"]
        if not os.path.isabs(cpath):
            cpath = os.path.join(os.path.dirname(os.path.abspath(path)), cpath)
        chol_data = np.load(cpath)
        scale_L = int(c["scale_L"])

    idx = np.arange(1 << n, dtype=np.int64)

    def bit(i):
        return (idx >> (n - 1 - i)) & 1

    def perm_img(perm):
        img = np.zeros_like(idx)
        for i in range(n):
            img |= bit(i) << (n - 1 - perm[i])
        return img

    pc = sum(bit(i) for i in range(n))
    ok = True
    dims = []

    # Precompute bond pairs from triangles with integer weights
    bond_weights = {}
    for t, w in zip(tris, wgts):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            e = (min(a, b), max(a, b))
            bond_weights[e] = bond_weights.get(e, 0) + w

    for nup in range(n + 1):
        sec = idx[pc == nup]
        d = len(sec)
        dims.append(d)
        sec_pos = np.full(1 << n, -1, dtype=np.int64)
        sec_pos[sec] = np.arange(d, dtype=np.int64)

        # Build exact integer matrix M in sector nup using object dtype to guarantee zero overflow
        # M = (den * Q) * (h_denom * 4 H_eff) - (4 * num * Q * h_denom) * I
        #     + (den * h_denom) * sum_k mu_k ((P_a + P_a^T) - (P_b + P_b^T))
        M = np.zeros((d, d), dtype=object)

        # Diagonal constant from -4 * num * Q * h_denom - (den * Q) * sum(bond_weights)
        diag_const = -4 * num * Q * h_denom
        for (i, j), w in bond_weights.items():
            # 4 S_i . S_j = 2 P_ij - I
            perm = list(range(n))
            perm[i], perm[j] = j, i
            img = perm_img(perm)[sec]
            cols = sec_pos[img]
            coeff = 2 * den * Q * w
            for r in range(d):
                M[r, int(cols[r])] += coeff
            diag_const -= den * Q * w

        for r in range(d):
            M[r, r] += diag_const

        # Symmetry equalities
        eq_scale = den * h_denom
        for eq in c["equalities"]:
            mu = int(eq["mu"])
            if mu == 0:
                continue
            c_eq = eq_scale * mu
            img_a = perm_img([int(x) for x in eq["perm_a"]])[sec]
            cols_a = sec_pos[img_a]
            img_b = perm_img([int(x) for x in eq["perm_b"]])[sec]
            cols_b = sec_pos[img_b]
            for r in range(d):
                ca = int(cols_a[r])
                cb = int(cols_b[r])
                M[r, ca] += c_eq
                M[ca, r] += c_eq
                M[r, cb] -= c_eq
                M[cb, r] -= c_eq

        # Verify positive definiteness in exact integer arithmetic
        if d <= 150:
            good = bareiss_positive_definite(M.tolist())
        else:
            assert chol_data is not None, f"Sector d={d} > 150 requires cholesky_file"
            L_int = chol_data[f"L_{nup}"].astype(np.int64)
            good = cholesky_sdd_positive_definite(M, L_int, scale_L)
        if not good:
            log(f"  S_z sector nup={nup} (dim {d}): M is NOT proved positive definite")
        ok = ok and good

    verdict = "VERIFIED" if ok else "REJECTED"
    log(
        f"{verdict}: e_0 > {num}/{den} = {num / den:.8f} J; patch N={n}, symmetry={kind}, "
        f"{len(c['equalities'])} equalities, sectors={dims}, file={path}"
    )
    return ok


if __name__ == "__main__":
    res = [verify(p) for p in sys.argv[1:]]
    sys.exit(0 if all(res) else 1)
