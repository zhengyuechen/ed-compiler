#!/usr/bin/env python3
"""The reflection of the cylinder around its axis direction, P: y -> y0 - y, applied to a saved state.

    reflect_state.py ENGINE_DIR Lx c out_dir file.npz [file.npz ...]        writes out_dir/<name>_P.npz

Why.  On a YC cylinder with an odd number of rings the exchange of the two ends, G, needs half a translation around the
cylinder: G^2 = T and P G P^-1 = T^-1 G.  At momentum pi (T = -1; K = 2 on YC8) G has the eigenvalues +-i and P
exchanges them, so every level of that sector is at least twofold degenerate; the partner of a state is its image
under P.  (The mirror tool edc_dmrg_mirror applies G up to a fixed phase; it does not give the partner.)

How.  P permutes the spins inside every layer.  The layer basis of the engine is invariant under P x (complex
conjugation), so P b_s = conj(b_s): a state with label (m, k) goes to label (m, -k), by a REAL orthogonal matrix
R = B^dagger conj(B) between the two blocks (checked here).  The image of a matrix-product state is therefore the same
tensors with R on the physical index and every bond label (m, k) renamed (m, -k); the tensors stay real, the canonical
form and the norm are unchanged, the total momentum K goes to -K (K = 0 and K = c/2 stay).

The output file has the format of edc_dmrg_state.save_state and can be read by every tool that reads a saved state.
Printed: the norm, and for K = -K the overlap <state|P state> (cross_k.Pair).  Tested in test_cross_k.py against the
vector on the spins with the site permutation applied."""
import sys, os, json, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import cross_k as ck


def reflection_blocks(model):
    """Per site kind: {q: (q', R)} with R (n_q' x n_q) real orthogonal, P b_s = sum_s' R[s', s] b_s'."""
    lat = model.lat; mod = model.mod; out = []
    for ki, kd in enumerate(model.kinds):
        l = model.site_kind.index(ki); Pp = lat.P[l]; d = kd.S; codes = np.arange(d, dtype=np.int64); refl = np.zeros(d, dtype=np.int64)
        for a in range(kd.n):
            refl |= ((codes >> a) & 1) << Pp[a]
        PU = np.zeros_like(kd.Ur); PU[refl] = kd.Ur.conj()
        assert np.abs(PU - kd.Ur).max() < 1e-9, 'the layer basis is not invariant under reflection x conjugation'
        blocks = {}
        for (m, k), idx in kd.blocks.items():
            tgt = kd.blocks[(m, (-k) % kd.c)]; Rb = kd.Ur[:, tgt].conj().T @ kd.Ur[:, idx].conj()
            assert np.abs(Rb.imag).max() < 1e-10 and np.abs(Rb.real @ Rb.real.T - np.eye(len(tgt))).max() < 1e-9, 'the reflection is not real orthogonal in the layer basis'
            blocks[(m, k % mod)] = ((m, (-k) % mod), Rb.real.copy())
        out.append(blocks)
    return out


def reflect(ed, model, A, R=None):
    """cross_k.State -> the State of P|A>."""
    n = model.n; mod = model.mod; R = R or reflection_blocks(model); flip = lambda l: (l[0], (-l[1]) % mod)
    new = object.__new__(type(A)); new.model = model; new.n = n; new.head = dict(A.head); new.name = A.name + '_P'; new.bond = []
    for r in range(n+1):
        b0 = A.bond[r]; old = {(int(m), int(k)): int(dd) for m, k, dd in zip(b0.m, b0.k, b0.dims)}; b = ed.Bond(sorted(flip(l) for l in old), mod, model.lat.N)
        b.dims[:] = [old[flip((int(m), int(k)))] for m, k in zip(b.m, b.k)]; new.bond.append(b)
    new.plan = [ed.Plan(model, r, new.bond[r], new.bond[r+1]) for r in range(n)]; new.M = [np.zeros(p.size) for p in new.plan]
    for r in range(n):
        Rk = R[model.site_kind[r]]; src = A.blocks(r); used = 0
        for li, q, o0, o1, Di, Ci, c0, nq, w in new.layout(r):
            X = src.get((flip(li), flip(q)))
            if X is None:
                continue
            q2, Rb = Rk[flip(q)]; assert q2 == q and X.shape == (Di, Rb.shape[1], w) and Rb.shape[0] == nq
            new.M[r][o0:o1].reshape(Di, Ci)[:, c0:c0+nq*w] = np.tensordot(Rb, X, axes=([1], [1])).transpose(1, 0, 2).reshape(Di, nq*w); used += 1
        assert used == len(src) and new.M[r].size == A.M[r].size and abs(np.linalg.norm(new.M[r])-np.linalg.norm(A.M[r])) < 1e-9*max(1.0, np.linalg.norm(A.M[r]))
    new.label = flip(A.label)
    return new


def save(state, path, **meta):
    head = dict(state.head); head['K'] = int(state.label[1]); head['nup'] = int(state.label[0]); head['meta'] = dict(head.get('meta') or {}, **meta)
    head['saved'] = time.strftime('%Y-%m-%d %H:%M:%S'); arr = {'head': np.array(json.dumps(head))}
    for r in range(state.n+1):
        b = state.bond[r]; arr[f'm{r}'] = b.m.astype(np.int32); arr[f'k{r}'] = b.k.astype(np.int32); arr[f'd{r}'] = b.dims.astype(np.int32)
    for r in range(state.n):
        arr[f'M{r}'] = np.asarray(state.M[r], dtype=np.float64)
    np.savez(path, **arr)


if __name__ == '__main__':
    V = sys.argv[1]; ed, _ = ck._setup(V); Lx, c = int(sys.argv[2]), int(sys.argv[3]); outd = sys.argv[4]; files = sys.argv[5:]; t0 = time.perf_counter()
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); R = reflection_blocks(model); os.makedirs(outd, exist_ok=True)
    print(f'{lat.name}, {lat.N} spins: reflection y -> {lat.y0} - y of saved states', flush=True)
    for f in files:
        A = ck.State(ed, model, f); B = reflect(ed, model, A, R); out = os.path.join(outd, A.name + '_P.npz')
        save(B, out, reflected_from=os.path.basename(f), tool='reflect_state.py'); line = f'{A.name}: label {A.label} -> {B.label}, written {out}'
        if A.label == B.label:
            line += f'; <state|P state> = {ck.Pair(A, B).value:+.10f}'
        print(line + f'   {time.perf_counter()-t0:.0f} s', flush=True)
