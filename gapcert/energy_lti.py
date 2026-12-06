#!/usr/bin/env python3
"""SU(2) + point-group block-diagonalized LTI-SDP energy lower-bound solver & exact integer certifier.

Generates exact integer certificates verified standalone by gapcert/verify_energy_lti.py.
Supports:
  - p9 (9 sites, 12 bonds, C2 or D6)
  - p12_star (12-site star of David, 18 bonds, C2 or D6)

Usage:
    python gapcert/energy_lti.py solve p9 C2
    python gapcert/energy_lti.py cert p9 C2 cert_p9_C2.json
    python gapcert/energy_lti.py cert p12_star D6 cert_p12_star_D6.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gapcert import ipm
from gapcert.verify_energy_lti import adjacent, allowed_maps, d6_matrices, is_site


# ---------------------------------------------------------------------------
# 1. Exact patches in (p, q) coordinates
# ---------------------------------------------------------------------------

def patch_p9():
    """9-site patch (central up-triangle + 3 down-triangles, same as gapcert/local.py)."""
    pq = [
        (-1, -1), (0, -1), (-1, 0),   # T0 (up)
        (-2, -1), (-1, -2),           # T1 (down, with 0)
        (1, -1), (1, -2),             # T2 (down, with 1)
        (-1, 1), (-2, 1),             # T3 (down, with 2)
    ]
    tris = [[0, 1, 2], [0, 3, 4], [1, 5, 6], [2, 7, 8]]
    wgts = [1, 1, 1, 1]
    h_denom = 6  # sum(wgts)/h_denom = 4/6 = 2/3
    return pq, tris, wgts, h_denom


def patch_p12_star():
    """12-site David star centered at hexagon (0,0), manifestly D6-invariant."""
    pq = [
        (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1),   # 0..5: central hexagon
        (1, 1), (-1, 2), (-2, 1), (-1, -1), (1, -2), (2, -1), # 6..11: outer tips
    ]
    tris = [
        [0, 1, 6], [1, 2, 7], [2, 3, 8],
        [3, 4, 9], [4, 5, 10], [5, 0, 11],
    ]
    wgts = [1, 1, 1, 1, 1, 1]
    h_denom = 9  # sum(wgts)/h_denom = 6/9 = 2/3
    return pq, tris, wgts, h_denom


PATCHES = {
    "p9": patch_p9,
    "p12_star": patch_p12_star,
}


# ---------------------------------------------------------------------------
# 2. SU(2) highest-weight basis (spin-1/2^N, fast & exact)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def cg_coeff(two_j1: int, two_m1: int, two_j2: int, two_m2: int, two_J: int, two_M: int) -> float:
    if two_m1 + two_m2 != two_M:
        return 0.0
    if abs(two_m1) > two_j1 or abs(two_m2) > two_j2 or abs(two_M) > two_J:
        return 0.0
    if two_J < abs(two_j1 - two_j2) or two_J > two_j1 + two_j2 or (two_j1 + two_j2 - two_J) % 2 != 0:
        return 0.0
    a = (two_j1 + two_j2 - two_J) // 2
    b = (two_j1 - two_j2 + two_J) // 2
    c = (-two_j1 + two_j2 + two_J) // 2
    d = (two_j1 + two_j2 + two_J) // 2 + 1
    pref = math.sqrt((two_J + 1) * math.factorial(a) * math.factorial(b) * math.factorial(c) / math.factorial(d))
    pref *= math.sqrt(
        math.factorial((two_j1 + two_m1) // 2)
        * math.factorial((two_j1 - two_m1) // 2)
        * math.factorial((two_j2 + two_m2) // 2)
        * math.factorial((two_j2 - two_m2) // 2)
        * math.factorial((two_J + two_M) // 2)
        * math.factorial((two_J - two_M) // 2)
    )
    k_min = max(0, (two_j2 - two_J - two_m1) // 2, (two_j1 - two_J + two_m2) // 2)
    k_max = min(a, (two_j1 - two_m1) // 2, (two_j2 + two_m2) // 2)
    tot = 0.0
    for k in range(k_min, k_max + 1):
        denom = (
            math.factorial(k)
            * math.factorial(a - k)
            * math.factorial((two_j1 - two_m1) // 2 - k)
            * math.factorial((two_j2 + two_m2) // 2 - k)
            * math.factorial((two_J - two_j2 + two_m1) // 2 + k)
            * math.factorial((two_J - two_j1 - two_m2) // 2 + k)
        )
        tot += ((-1.0) ** k) / denom
    return pref * tot


def build_su2_hw_spin_half(n: int) -> Dict[int, np.ndarray]:
    """Return {two_J: V_J} of shape (2^n, d_J) for n spin-1/2 sites."""
    # Site 0: m=+1/2 is index 1 (up), m=-1/2 is index 0 (down) -> matches bit(i) = 1 up!
    cur = {1: np.array([[[0.0], [1.0]], [[1.0], [0.0]]], dtype=np.float64)}  # (2, 2, 1): m_idx 0 is +1/2, 1 is -1/2
    s1 = cur[1]
    for step in range(1, n):
        only_hw = (step == n - 1)
        nxt: Dict[int, List[np.ndarray]] = {}
        D1 = 1 << step
        for two_j1, A in cur.items():
            d1 = A.shape[2]
            for two_J in range(abs(two_j1 - 1), two_j1 + 2, 2):
                m_vals = [two_J] if only_hw else list(range(two_J, -two_J - 1, -2))
                tower = np.zeros((len(m_vals), D1 * 2, d1), dtype=np.float64)
                for m_out, two_M in enumerate(m_vals):
                    for i2, two_m2 in enumerate((1, -1)):
                        two_m1 = two_M - two_m2
                        if abs(two_m1) > two_j1:
                            continue
                        i1 = (two_j1 - two_m1) // 2
                        c = cg_coeff(two_j1, two_m1, 1, two_m2, two_J, two_M)
                        if abs(c) > 1e-15:
                            # kron(A[i1], s1[i2]) where s1[0]=[0,1], s1[1]=[1,0]
                            up_bit = 1 - i2
                            tower[m_out, up_bit::2, :] += c * A[i1]
                nxt.setdefault(two_J, []).append(tower)
        cur = {two_J: np.concatenate(parts, axis=2) for two_J, parts in nxt.items()}
    return {two_J: arr[0] for two_J, arr in cur.items()}


def perm_on_su2(hw: Dict[int, np.ndarray], n: int, perm: Sequence[int]) -> Dict[int, np.ndarray]:
    """Compute U_J = V_J^T P_perm V_J where P_perm maps spin at site i to perm[i]."""
    idx = np.arange(1 << n, dtype=np.int64)
    img = np.zeros_like(idx)
    for i in range(n):
        bit_i = (idx >> (n - 1 - i)) & 1
        img |= bit_i << (n - 1 - perm[i])
    out = {}
    for two_J, V in hw.items():
        # (P_perm V)[img, :] = V[idx, :]
        PV = np.empty_like(V)
        PV[img] = V
        out[two_J] = V.T @ PV
    return out


# ---------------------------------------------------------------------------
# 3. Point-group block-diagonalization of SU(2) sectors
# ---------------------------------------------------------------------------

def patch_automorphisms(pq, kind: str) -> Tuple[str, List[List[int]]]:
    """Return global automorphisms of the patch itself under symmetry `kind`."""
    where = {tuple(p): i for i, p in enumerate(pq)}
    n = len(pq)
    if kind == "C1":
        return "none", []
    if kind == "C2":
        mats = [np.eye(2, dtype=np.int64), -np.eye(2, dtype=np.int64)]
    elif kind == "D6":
        mats = d6_matrices()
    else:
        raise ValueError(kind)

    autos = []
    seen = set()
    for R in mats:
        r00, r01 = int(R[0, 0]), int(R[0, 1])
        r10, r11 = int(R[1, 0]), int(R[1, 1])
        for m in range(-6, 7):
            for n_ in range(-6, 7):
                g = {}
                for i, (p, q) in enumerate(pq):
                    np_ = (r00 * p + r01 * q + 2 * m, r10 * p + r11 * q + 2 * n_)
                    if np_ in where:
                        g[i] = where[np_]
                if len(g) == n:
                    perm = tuple(g[i] for i in range(n))
                    if perm not in seen:
                        seen.add(perm)
                        autos.append(list(perm))
    return kind, autos


def group_block_bases(hw: Dict[int, np.ndarray], n: int, autos: List[List[int]]) -> Tuple[List[Tuple[int, np.ndarray]], Dict[int, np.ndarray]]:
    """Decompose each SU(2) sector into invariant subspaces of `autos` (for C2 or D6).
    Returns:
      blocks: list of (two_J, Q_block) where Q_block has shape (d_J, d_sub) orthonormal columns
      U_autos: list of {two_J: U_g}
    Even simpler: pick a random symmetric matrix R_J, average over autos:
      R_avg = (1/|G|) sum_{g in G} U_g R_J U_g^T.
    No! Different irreps get different random eigenvalues, wait: 2D irreps have 2-fold degenerate
    eigenvalues, which gives 2D invariant subspaces! Actually, for any abelian/D6 group we want
    EACH irrep subspace as ONE block (not split into random 1D subspaces inside an irrep!).
    Using exact group projectors (C2: +-1; D6: A1, A2, B1, B2, E1+, E1-, E2+, E2-) gives exact blocks!
    """
    if len(autos) <= 1:
        return [(two_J, np.eye(V.shape[1])) for two_J, V in sorted(hw.items())], {}

    U_list = [perm_on_su2(hw, n, p) for p in autos]

    if len(autos) == 2:
        # C2: find the non-identity involution
        inv_perm = [p for p in autos if p != list(range(n))][0]
        U_inv = perm_on_su2(hw, n, inv_perm)
        blocks = []
        for two_J in sorted(hw.keys()):
            evals, evecs = np.linalg.eigh(U_inv[two_J])
            for sign in (1.0, -1.0):
                mask = np.abs(evals - sign) < 1e-6
                if np.any(mask):
                    blocks.append((two_J, evecs[:, mask]))
        return blocks, U_list

    if len(autos) == 12:
        # D6: find an order-6 element r and an order-2 reflection s (srs = r^-1)
        def compose(p1, p2):
            return [p1[x] for x in p2]

        def order(p):
            cur = list(p)
            for k in range(1, 13):
                if cur == list(range(n)):
                    return k
                cur = compose(p, cur)
            return 0

        r_perm = [p for p in autos if order(p) == 6][0]
        r2_perm = compose(r_perm, r_perm)
        r3_perm = compose(r_perm, r2_perm)
        r4_perm = compose(r_perm, r3_perm)
        r5_perm = compose(r_perm, r4_perm)
        rot_powers = [list(range(n)), r_perm, r2_perm, r3_perm, r4_perm, r5_perm]
        s_perm = [p for p in autos if p not in rot_powers and order(p) == 2][0]

        U_rot = [perm_on_su2(hw, n, p) for p in rot_powers]
        U_s = perm_on_su2(hw, n, s_perm)

        blocks = []
        for two_J in sorted(hw.keys()):
            d = hw[two_J].shape[1]
            Ur = U_rot[1][two_J]
            Us = U_s[two_J]
            # Character projectors on C6:
            # k=0: A (r->1), k=3: B (r->-1), k=1,5: E1 (2*cos(pi/3)=1), k=2,4: E2 (2*cos(2pi/3)=-1)
            # Projectors in D6:
            Ur_p = [U_rot[m][two_J] for m in range(6)]
            P_A = sum(Ur_p) / 6.0
            P_B = sum(((-1.0) ** m) * Ur_p[m] for m in range(6)) / 6.0
            P_E1 = sum(2.0 * math.cos(m * math.pi / 3.0) * Ur_p[m] for m in range(6)) / 6.0
            P_E2 = sum(2.0 * math.cos(2.0 * m * math.pi / 3.0) * Ur_p[m] for m in range(6)) / 6.0
            Ps_p = 0.5 * (np.eye(d) + Us)
            Ps_m = 0.5 * (np.eye(d) - Us)

            for P_c in (P_A, P_B, P_E1, P_E2):
                for P_s in (Ps_p, Ps_m):
                    P = 0.5 * (P_c @ P_s + P_s @ P_c)
                    evals, evecs = np.linalg.eigh(P)
                    mask = evals > 0.5
                    if np.any(mask):
                        blocks.append((two_J, evecs[:, mask]))
        return blocks, U_list

    # Fallback: no splitting
    return [(two_J, np.eye(V.shape[1])) for two_J, V in sorted(hw.items())], U_list


# ---------------------------------------------------------------------------
# 4. Exact integer symmetry-equality generation & deduplication
# ---------------------------------------------------------------------------

def enumerate_symmetry_equalities(pq, kind: str, max_sub: int = 6):
    """Enumerate all candidate integer equalities (perm_a, perm_b) induced by allowed_maps(pq, kind)."""
    n = len(pq)
    maps = allowed_maps(pq, kind)
    # Group sub-patch pairs (S_a, S_b) with S_a <= S_b
    # Note: for k=3 (triangles), k=4, k=5 (bowties), k=6 (hexagons)
    # Only keep maximal or relevant sub-patch maps (size >= 3)
    eqs = []
    seen_pairs = set()
    # Sort maps by size descending so we prioritize maximal overlaps
    maps_sorted = sorted(maps, key=lambda g: len(g), reverse=True)
    for g in maps_sorted:
        dom = sorted(g.keys())
        k = len(dom)
        if k < 3 or k > max_sub:
            continue
        # All permutations of the k sites of the overlap (k <= max_sub; 120 for k = 5); duplicates are removed
        # later in the SU(2) x G block space.
        for sub_p in permutations(range(k)):
            if list(sub_p) == list(range(k)):
                continue
            pa = list(range(n))
            pb = list(range(n))
            for idx_i, site_i in enumerate(dom):
                pa[site_i] = dom[sub_p[idx_i]]
                pb[g[site_i]] = g[dom[sub_p[idx_i]]]
            if pa == pb:
                continue
            # Canonicalize (pa, pb) pair (unordered)
            pa_t, pb_t = tuple(pa), tuple(pb)
            key = (pa_t, pb_t) if pa_t < pb_t else (pb_t, pa_t)
            if key not in seen_pairs:
                seen_pairs.add(key)
                eqs.append((pa, pb))
    return eqs


def build_and_solve(patch_name: str, kind: str, max_sub: int = 5, verbose: bool = True):
    t0 = time.time()
    pq, tris, wgts, h_denom = PATCHES[patch_name]()
    n = len(pq)
    hw = build_su2_hw_spin_half(n)
    _, autos = patch_automorphisms(pq, kind)
    blocks, U_autos = group_block_bases(hw, n, autos)
    block_sizes = [Q.shape[1] for _, Q in blocks]
    if verbose:
        print(f"[{patch_name} {kind}] N={n}, |G_patch|={len(autos)}, blocks={len(blocks)}, max_block={max(block_sizes)}")

    def to_blocks(op_su2: Dict[int, np.ndarray], avg_group: bool = True) -> List[np.ndarray]:
        if avg_group and U_autos:
            avg = {two_J: np.zeros_like(mat) for two_J, mat in op_su2.items()}
            inv_g = 1.0 / len(U_autos)
            for Ug in U_autos:
                for two_J, mat in op_su2.items():
                    avg[two_J] += inv_g * (Ug[two_J].T @ mat @ Ug[two_J])
            op_su2 = avg
        out = []
        for two_J, Q in blocks:
            M = Q.T @ op_su2[two_J] @ Q
            out.append(0.5 * (M + M.T))
        return out

    # Build H_eff in SU(2) blocks: H_eff = (1 / (4 * h_denom)) * sum_t w_t * (4 H_t)
    # 4 H_t = sum_{(i,j) in t} (2 P_ij - I)
    H_su2 = {two_J: np.zeros((V.shape[1], V.shape[1]), dtype=np.float64) for two_J, V in hw.items()}
    for t, w in zip(tris, wgts):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            perm = list(range(n))
            perm[a], perm[b] = b, a
            Up = perm_on_su2(hw, n, perm)
            for two_J in H_su2:
                H_su2[two_J] += (w / (4.0 * h_denom)) * (2.0 * Up[two_J] - np.eye(Up[two_J].shape[0]))
    H_blks = to_blocks(H_su2, avg_group=True)

    # Enumerate & deduplicate symmetry equalities in the block-diagonalized space
    cand_eqs = enumerate_symmetry_equalities(pq, kind, max_sub=max_sub)
    if verbose:
        print(f"  Candidate equalities (max_sub={max_sub}): {len(cand_eqs)}")

    # Dual LMI: maximize E subject to C_k - E I_k + sum_i y_i Delta_{k,i} >= 0 in every block k.
    # ipm.solve_lmi maximizes b . y subject to C_k - sum_i y_i A_k[i] >= 0, so y_0 = E (b_0 = 1, A_k[0] = I_k)
    # and y_1..y_m multiply the equalities (b_i = 0, A_k[i] = -Delta_i), Delta_i = (P_a + P_a^T) - (P_b + P_b^T).
    # Deduplicate Delta_i using QR on stacked flattened blocks
    basis_vecs = []
    kept_eqs = []
    delta_blks_list = []

    # Cache perm_on_su2 for each unique permutation
    perm_cache: Dict[Tuple[int, ...], Dict[int, np.ndarray]] = {}
    for pa, pb in cand_eqs:
        pa_t, pb_t = tuple(pa), tuple(pb)
        if pa_t not in perm_cache:
            perm_cache[pa_t] = perm_on_su2(hw, n, pa)
        if pb_t not in perm_cache:
            perm_cache[pb_t] = perm_on_su2(hw, n, pb)
        Ua, Ub = perm_cache[pa_t], perm_cache[pb_t]
        D_su2 = {
            two_J: (Ua[two_J] + Ua[two_J].T) - (Ub[two_J] + Ub[two_J].T)
            for two_J in hw
        }
        D_blks = to_blocks(D_su2, avg_group=True)
        vec = np.concatenate([M.ravel() for M in D_blks])
        norm = np.linalg.norm(vec)
        if norm < 1e-11:
            continue
        # Modified Gram-Schmidt against basis_vecs
        v = vec.copy()
        for qv in basis_vecs:
            v -= np.dot(v, qv) * qv
        r_norm = np.linalg.norm(v)
        if r_norm > 1e-9 * norm:
            basis_vecs.append(v / r_norm)
            kept_eqs.append((pa, pb))
            delta_blks_list.append(D_blks)

    m_vars = 1 + len(kept_eqs)
    if verbose:
        print(f"  Independent equality variables: {len(kept_eqs)} (setup {time.time()-t0:.2f}s)")

    C = H_blks
    A = []
    for bk, (_, Q) in enumerate(blocks):
        d = Q.shape[1]
        Ak = np.zeros((m_vars, d, d), dtype=np.float64)
        Ak[0] = np.eye(d)
        for idx_i, D_blks in enumerate(delta_blks_list):
            Ak[1 + idx_i] = -D_blks[bk]
        A.append(Ak)
    b = np.zeros(m_vars, dtype=np.float64)
    b[0] = 1.0

    r = ipm.solve_lmi(C, A, b, tol=1e-9, maxit=150, verbose=False)
    E_raw = float(r["y"][0])
    # Exact dual feasibility check in floating point across all blocks
    min_ev = min(float(np.linalg.eigvalsh(S)[0]) for S in r["S"])
    E_float_cert = E_raw + min(0.0, min_ev)
    if verbose:
        print(
            f"  IPM status={r['status']} it={r['it']} E_raw={E_raw:.8f} "
            f"min_ev={min_ev:.2e} E_cert={E_float_cert:.8f} ({time.time()-t0:.2f}s)"
        )
    return {
        "patch": patch_name,
        "symmetry": kind,
        "pq": pq,
        "tris": tris,
        "wgts": wgts,
        "h_denom": h_denom,
        "autos": autos,
        "E_raw": E_raw,
        "E_float_cert": E_float_cert,
        "y": r["y"],
        "kept_eqs": kept_eqs,
        "status": r["status"],
        "solve_s": time.time() - t0,
    }


def _conj_perm(g: List[int], p: List[int]) -> List[int]:
    """Conjugate permutation p by g: (g^{-1} o p o g)[i] = g_inv[p[g[i]]] (for U_g^T P_p U_g)."""
    n = len(g)
    g_inv = [0] * n
    for i, gi in enumerate(g):
        g_inv[gi] = i
    return [g_inv[p[g[i]]] for i in range(n)]


def write_certificate(res: dict, out_path: str, margin: float = 5e-6, Q: int = 10_000_000, scale_L: int = 1024):
    """Quantize dual multipliers to exact integers and write certificate (+ Cholesky .npz if N > 9)."""
    pq = res["pq"]
    n = len(pq)
    tris, wgts, h_denom = res["tris"], res["wgts"], res["h_denom"]
    autos = res.get("autos") or [list(range(n))]
    g_size = len(autos)
    bonds = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(i + 1, n) if adjacent(pq[i], pq[j])})

    # Choose rational bound slightly below E_float_cert
    den = 1_000_000
    num = int(math.floor((res["E_float_cert"] - margin) * den))

    # Since the solver averaged equalities over autos (1/g_size * sum_g), multiply Q by g_size
    # so each expanded image in the orbit gets exact integer multiplier mu = round(4 * Q * y_k)!
    Q_eff = Q * g_size
    y_eq = res["y"][1:]
    mus = [int(round(4.0 * Q * float(yv))) for yv in y_eq]

    equalities = []
    for (pa, pb), mu in zip(res["kept_eqs"], mus):
        if mu == 0:
            continue
        for g in autos:
            equalities.append({"perm_a": _conj_perm(g, pa), "perm_b": _conj_perm(g, pb), "mu": mu})

    cert = {
        "patch": {"name": res["patch"], "pq": pq, "bonds": [list(e) for e in bonds]},
        "symmetry": res["symmetry"],
        "H_triangles": tris,
        "H_weights": wgts,
        "H_denom": h_denom,
        "bound": [num, den],
        "Q": Q_eff,
        "equalities": equalities,
    }

    if n > 9:
        # Compute integer Cholesky factors for sectors with d > 150
        idx = np.arange(1 << n, dtype=np.int64)
        def bit(i):
            return (idx >> (n - 1 - i)) & 1
        def perm_img(perm):
            img = np.zeros_like(idx)
            for i in range(n):
                img |= bit(i) << (n - 1 - perm[i])
            return img

        pc = sum(bit(i) for i in range(n))
        bond_weights = {}
        for t, w in zip(tris, wgts):
            for a, b_ in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                e = (min(a, b_), max(a, b_))
                bond_weights[e] = bond_weights.get(e, 0) + w

        chol_dict = {}
        for nup in range(n + 1):
            sec = idx[pc == nup]
            d = len(sec)
            if d <= 150:
                continue
            sec_pos = np.full(1 << n, -1, dtype=np.int64)
            sec_pos[sec] = np.arange(d, dtype=np.int64)
            M = np.zeros((d, d), dtype=np.float64)
            diag_const = -4.0 * num * Q_eff * h_denom
            for (i, j), w in bond_weights.items():
                perm = list(range(n))
                perm[i], perm[j] = j, i
                cols = sec_pos[perm_img(perm)[sec]]
                M[np.arange(d), cols] += 2.0 * den * Q_eff * w
                diag_const -= den * Q_eff * w
            M[np.arange(d), np.arange(d)] += diag_const
            eq_scale = float(den * h_denom)
            for eq in equalities:
                c_eq = eq_scale * eq["mu"]
                ca = sec_pos[perm_img(eq["perm_a"])[sec]]
                cb = sec_pos[perm_img(eq["perm_b"])[sec]]
                rows = np.arange(d)
                M[rows, ca] += c_eq
                M[ca, rows] += c_eq
                M[rows, cb] -= c_eq
                M[cb, rows] -= c_eq
            # Shift slightly below M so R = scale_L^2 M - L L^T has positive diagonal & strict diag dominance
            ev_min = float(np.linalg.eigvalsh(M)[0])
            assert ev_min > 0, f"Quantized M in sector nup={nup} not PD: min_eig={ev_min}"
            eps_shift = min(0.25 * ev_min, 1e-4 * float(np.mean(np.diag(M))))
            L_f = np.linalg.cholesky(M - eps_shift * np.eye(d))
            L_int = np.round(L_f * scale_L).astype(np.int64)
            chol_dict[f"L_{nup}"] = L_int

        npz_name = os.path.splitext(os.path.basename(out_path))[0] + "_chol.npz"
        npz_path = os.path.join(os.path.dirname(os.path.abspath(out_path)), npz_name)
        np.savez(npz_path, **chol_dict)
        cert["cholesky_file"] = npz_name
        cert["scale_L"] = scale_L

    with open(out_path, "w") as f:
        json.dump(cert, f, indent=2)
    print(f"Wrote certificate {out_path} (bound > {num}/{den} = {num/den:.8f} J)")
    return cert


if __name__ == "__main__":
    cmd = sys.argv[1]
    patch = sys.argv[2]
    kind = sys.argv[3]
    res = build_and_solve(patch, kind, max_sub=5, verbose=True)
    if cmd == "cert":
        out = sys.argv[4]
        write_certificate(res, out)
