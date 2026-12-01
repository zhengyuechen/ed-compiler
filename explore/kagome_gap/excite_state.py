#!/usr/bin/env python3
"""A spin flip on one layer applied to a saved state, written as a state file of the new sector (kagome gap stage 4,
start the search for the triplet from a spin excitation in the middle of the cylinder).

    excite_state.py ENGINE_DIR Lx c out.npz state.npz layer=x K=1 op=p|m|s|id

|new> = O |state> / norm,  O = cross_k.spin_operators(layer kind, K, '+')[op]: the spin-raising operator of momentum K on
layer x; on a ring, op=p / m is the sum / difference of its two sublattices over sqrt 2, on a c-spin layer op=s.  The
new state has one more up spin and momentum K_state + K.

How.  The centre of the saved state is moved to layer x (QR of the blocks, nothing truncated; the bond dimension of a
label can only shrink to the number of rows that reach it).  O acts on the physical index of the centre tensor: the
block of layer label q goes to the block of label q + (1, K), by a matrix that is real up to one overall phase (dropped).
Every bond to the right of the layer carries the label of everything to its left, so its labels all move by (1, K); the
tensors right of the layer are unchanged.  The result is a canonical state with its centre on layer x; its norm before
normalisation is sqrt(<state| O^dagger O |state>) and is printed (cross_k what=norm gives the same number).
op=id: no operator, the same state written with its centre on layer x (start of a window run in the state's own sector).

Test: test_cross_k.py (the vector on the spins, the norm, and the file read back by the engine)."""
import sys, os, json, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import cross_k as ck


def sector_bonds(model, nup, K):
    """The labels of every bond for the sector (nup, K), as the engine builds them."""
    mod = model.mod; n = model.n; add = lambda a, q: (a[0]+q[0], (a[1]+q[1]) % mod); sub = lambda a, q: (a[0]-q[0], (a[1]-q[1]) % mod)
    kinds = [model.kinds[s] for s in model.site_kind]; left = [{(0, 0)}]
    for r in range(n):
        left.append({add(a, q) for a in left[-1] for q in kinds[r].sectors})
    right = [None]*(n+1); right[n] = {(nup, K % mod)}
    for r in range(n-1, -1, -1):
        right[r] = {sub(b, q) for b in right[r+1] for q in kinds[r].sectors}
    return [sorted(left[r] & right[r]) for r in range(n+1)]


def from_blocks(ed, model, label, layers, head, name):
    """A cross_k.State from block tensors: layers[r] = {(left label, layer label): array (D_left, states, D_right)}."""
    n = model.n; mod = model.mod; add = lambda a, q: (a[0]+q[0], (a[1]+q[1]) % mod); labs = sector_bonds(model, *label)
    dims = [dict() for _ in range(n+1)]; dims[0][(0, 0)] = 1; dims[n][(label[0], label[1] % mod)] = 1
    for r in range(n):
        for (li, q), X in layers[r].items():
            for b, lab, d in ((r, li, X.shape[0]), (r+1, add(li, q), X.shape[2])):
                assert dims[b].setdefault(lab, d) == d, 'blocks of one bond label with different sizes'
    new = object.__new__(ck.State); new.model = model; new.n = n; new.head = dict(head); new.name = name; new.bond = []
    for r in range(n+1):
        assert set(dims[r]) <= set(labs[r]), f'bond {r}: a label outside the sector'
        b = ed.Bond(labs[r], mod, model.lat.N); b.dims[:] = [dims[r].get((int(m), int(k)), 0) for m, k in zip(b.m, b.k)]; new.bond.append(b)
    new.plan = [ed.Plan(model, r, new.bond[r], new.bond[r+1]) for r in range(n)]; new.M = [np.zeros(p.size) for p in new.plan]
    for r in range(n):
        used = 0
        for li, q, o0, o1, Di, Ci, c0, nq, w in new.layout(r):
            X = layers[r].get((li, q))
            if X is not None:
                new.M[r][o0:o1].reshape(Di, Ci)[:, c0:c0+nq*w] = X.reshape(Di, nq*w); used += 1
        assert used == len(layers[r]), f'layer {r}: {len(layers[r])-used} blocks have no place in the sector'
    new.label = (label[0], label[1] % mod)
    return new


def move_centre_right(layers, r, add):
    """Centre from layer r to r+1: QR of all blocks of layer r that end on one bond label."""
    by = {}
    for (li, q) in layers[r]:
        by.setdefault(add(li, q), []).append((li, q))
    Rm = {}
    for j, keys in by.items():
        A = np.concatenate([layers[r][k].reshape(-1, layers[r][k].shape[2]) for k in keys], axis=0); Q, Rm[j] = np.linalg.qr(A); off = 0
        for k in keys:
            Di, nq, _ = layers[r][k].shape; layers[r][k] = Q[off:off+Di*nq].reshape(Di, nq, Q.shape[1]); off += Di*nq
    layers[r+1] = {(lj, q): np.tensordot(Rm[lj], X, axes=([1], [0])) for (lj, q), X in layers[r+1].items() if lj in Rm}


def excite(ed, model, A, x, K, op, comp='+'):
    """(State of O|A> normalised, norm of O|A>)."""
    n = model.n; mod = model.mod; add = lambda a, q: (a[0]+q[0], (a[1]+q[1]) % mod); c0 = int(A.head.get('centre', 0)); assert c0 <= x, 'the centre of the state is right of the layer'
    layers = [A.blocks(r) for r in range(n)]
    for r in range(c0, x):
        move_centre_right(layers, r, add)
    if op == 'id':                                                    # no operator: the same state with its centre on layer x
        head = dict(A.head); head.update(centre=int(x), norm=1.0)
        new = from_blocks(ed, model, A.label, layers, head, f'{A.name}_x{x}'); new.head['bond_sizes'] = [int(b.dims.sum()) for b in new.bond]
        return new, float(np.sqrt(sum(float(np.sum(Y*Y)) for Y in layers[x].values())))
    kd = model.kinds[model.site_kind[x]]; dm = 1 if comp == '+' else -1; shift = (dm, K % mod); _, blocks = ck.layer_op(kd, ck.spin_operators(kd, K, comp)[op], (dm, K % kd.c), mod)
    big = max((Bm for _, Bm in blocks.values()), key=lambda b: np.abs(b).max()); ph = np.exp(1j*np.angle(big.flat[np.argmax(np.abs(big))])); newx = {}
    for (li, q), X in layers[x].items():
        hit = blocks.get(q)
        if hit is None:
            continue
        q2, Bm = hit; Bm = Bm/ph; assert np.abs(np.imag(Bm)).max() < 1e-9, 'the operator is not real up to a phase in the layer basis'
        newx[(li, q2)] = np.tensordot(np.real(Bm), X, axes=([1], [1])).transpose(1, 0, 2)
    nrm = float(np.sqrt(sum(float(np.sum(Y*Y)) for Y in newx.values()))); layers[x] = {k: Y/nrm for k, Y in newx.items()}
    for r in range(x+1, n):
        layers[r] = {(add(li, shift), q): X for (li, q), X in layers[r].items()}
    for r in range(x+1, n):                                            # bond labels that the operator emptied (it annihilates e.g. a fully polarised
        ok = {add(li, q) for (li, q) in layers[r-1]}                   # ring): the blocks hanging on them, to the right and to the left, go
        layers[r] = {k: X for k, X in layers[r].items() if k[0] in ok}
    for r in range(x-1, -1, -1):
        ok = {li for (li, q) in layers[r+1]}
        layers[r] = {k: X for k, X in layers[r].items() if add(*k) in ok}
    head = dict(A.head); head.update(centre=int(x), norm=1.0, energy=None, centre_residual=None)
    new = from_blocks(ed, model, (A.label[0]+dm, (A.label[1]+K) % mod), layers, head, f'{A.name}_x{x}K{K}{op}'); new.head['nup'] = new.label[0]; new.head['K'] = new.label[1]
    new.head['bond_sizes'] = [int(b.dims.sum()) for b in new.bond]
    return new, nrm


def save(state, path, **meta):
    head = dict(state.head); head['meta'] = dict(head.get('meta') or {}, **meta); head['saved'] = time.strftime('%Y-%m-%d %H:%M:%S'); arr = {'head': np.array(json.dumps(head))}
    for r in range(state.n+1):
        b = state.bond[r]; arr[f'm{r}'] = b.m.astype(np.int32); arr[f'k{r}'] = b.k.astype(np.int32); arr[f'd{r}'] = b.dims.astype(np.int32)
    for r in range(state.n):
        arr[f'M{r}'] = np.asarray(state.M[r], dtype=np.float64)
    np.savez(path, **arr)


if __name__ == '__main__':
    V = sys.argv[1]; ed, _ = ck._setup(V); Lx, c = int(sys.argv[2]), int(sys.argv[3]); out = sys.argv[4]; src = sys.argv[5]; opt = dict(a.split('=', 1) for a in sys.argv[6:]); t0 = time.perf_counter()
    lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); A = ck.State(ed, model, src); x = int(opt['layer']); K = int(opt.get('K', 1)); op = opt.get('op', 'p')
    B, nrm = excite(ed, model, A, x, K, op); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save(B, out, excited_from=os.path.basename(src), layer=x, K=K, op=op, norm_of_O_state=nrm, tool='excite_state.py')
    print(f'{lat.name}: {A.name} {A.label} -> spin flip {op} at momentum {K} on layer {x} ({len(lat.layers[x])} spins) -> label {B.label}; |O state| = {nrm:.8f} (norm^2 {nrm*nrm:.8f}); '
          f'largest bond {max(B.head["bond_sizes"])}; written {out}   {time.perf_counter()-t0:.0f} s', flush=True)
