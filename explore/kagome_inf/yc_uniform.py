#!/usr/bin/env python3
"""Infinite kagome cylinder YC(2c), zero twist, in the layer engine's representation: the uniform singlet
background by VUMPS (umps.py) and momentum-resolved S = 1 excitations on it (uexc.py).

    yc_uniform.py ENGINE_DIR out.json c D1:D2:... [rings=7] [exc=K:p/pi,K:p/pi,...] [nev=2] [excD=D] [tol=1e-8] [starts=0] [maxit=400]

Unit cell: layers 0-3 of the finite model = ring, layer of c spins at y = i + 1/4, ring, layer at y = i + 3/4
(two rings, 6c spins; the two layers of c spins sit at different heights, so one ring plus one layer is not a cell
of the labelled basis).  Sector sizes of every stage D: those of the four central bonds of the finite cylinder of
`rings` rings at the same D, made symmetric under M -> -M and K -> -K.  Every stage starts from the state of the stage
before, enlarged; if that does not converge (or with starts=n: always) also from random states; the lowest converged
candidate is kept.  A stage without a converged candidate is recorded as such and not used for excitations.

Per stage: energy per spin, the bond energies by class (per bond), VUMPS iterations, time, peak memory.
Bond classes (geometry, for the comparison with another program):
  ring r / + : bonds of ring r (r = 0, 1) whose triangle has its third spin in the layer to the right (+x);  ring r / - : to the left
  r > layer  : the bonds from ring r to the layer of c spins on its right;   layer > r : from the layer on its left
Excitations (exc=...): labels (+1, K): S_z = +1, momentum 2 pi K / c around; p = momentum per unit cell of two rings
along the axis.  The translation by ONE ring is a screw (one ring along, half a cell around); its square is the cell
translation times the translation by one cell around, so a level at (p, K) has screw momentum kappa with
2 kappa = p + 2 pi K / c: both kappa = p/2 + pi K / c and kappa + pi appear at the same (p, K) (zone folding)."""
import sys, os, json, time, resource, copy
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); V = sys.argv[1] if __name__ == '__main__' else os.path.join(here, '..', '..'); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap'))
import edc.dmrg.layer as ed
import umps, uexc
from cross_k import layer_op, classes_intra, classes_inter, COMPS


def rel(kd, lo, half=None):
    """Blocks of cross_k.layer_op (engine labels) -> labels relative to half filling (half: the label shift of the
    layer's position, umps.Cell.lhalf; n/2 for even layers)."""
    half = kd.n//2 if half is None else half; return {(m-half, k): ((m2-half, k2), B) for (m, k), ((m2, k2), B) in lo[1].items()}


def sym_dims(d, c, odd=0):
    """Sector sizes made symmetric under the spin flip and the reflection: (M, K) -> (odd - M, K), (M, -K); odd = parity of
    the number of spins left of the bond (umps labels M = up - floor(o/2))."""
    out = {}
    for (M, K), v in d.items():
        for key in ((M, K), (odd-M, K), (M, (-K) % c), (odd-M, (-K) % c)):
            out[key] = max(out.get(key, 0), v)
    return out


def bond_classes(psi, model):
    """Energy per bond of every class of the unit cell (name -> value) and the energy per spin from them."""
    cell = psi.cell; lat = model.lat; c = lat.c; mod = psi.mod; out = {}; ring = 0
    for l in range(cell.L):
        g = cell.layers[l]; kd = cell.kind[l]; AC = psi.AC[l]; one = umps.eye(psi.dims[l])
        if kd.n == 2*c:
            for name, bonds in classes_intra(kd).items():
                O = None
                for t, a, b in bonds:
                    for cx, cy, cf, dm in COMPS:
                        term = cf*(kd.op(cx, a) @ kd.op(cy, b)); O = term if O is None else O + term
                E = umps.tm_left(one, (0, 0), AC, AC, rel(kd, layer_op(kd, O.tocsr(), (0, 0), mod), cell.lhalf[l]), mod); v = sum(np.trace(x) for x in E.values())
                right = (name == 'a') == (ring % 2 == 0); out[f'ring {ring} / {"+" if right else "-"}'] = float(np.real(v))/c
        kr = cell.kind[(l+1) % cell.L]; A2 = psi.AR[(l+1) % cell.L]; v = 0.0
        for name, bonds in classes_inter(lat, g).items():
            for cx, cy, cf, dm in COMPS:
                for q in range(c):
                    X = None; Y = None
                    for t, a, b in bonds:
                        ph = np.exp(2j*np.pi*q*t/c); X = ph*kd.op(cx, a) if X is None else X + ph*kd.op(cx, a); Y = np.conj(ph)*kr.op(cy, b) if Y is None else Y + np.conj(ph)*kr.op(cy, b)
                    E1 = umps.tm_left(one, (0, 0), AC, AC, rel(kd, layer_op(kd, X.tocsr(), (dm, q % c), mod), cell.lhalf[l]), mod)
                    E2 = umps.tm_left(E1, (dm, q % mod), A2, A2, rel(kr, layer_op(kr, Y.tocsr(), (-dm, (-q) % c), mod), cell.lhalf[(l+1) % cell.L]), mod); v = v + (cf/c)*sum(np.trace(x) for x in E2.values())
        if kd.n == 2*c:
            out[f'{ring} > layer'] = float(np.real(v))/(2*c)
        else:
            out[f'layer > {(ring+1) % 2}'] = float(np.real(v))/(2*c); ring += 1
    nb = {k: (c if k.startswith('ring') else 2*c) for k in out}; return out, sum(out[k]*nb[k] for k in out)/sum(cell.nspin)


if __name__ == '__main__':
    outp = sys.argv[2]; c = int(sys.argv[3]); Ds = [int(x) for x in sys.argv[4].replace(':', ',').split(',')]; kw = dict(a.split('=', 1) for a in sys.argv[5:]); rings = int(kw.get('rings', 7)); nev = int(kw.get('nev', 2)); tol = float(kw.get('tol', 1e-8)); starts = int(kw.get('starts', 0)); maxit = int(kw.get('maxit', 400))
    exc = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in kw['exc'].split(',')] if kw.get('exc') else []; excD = [int(x) for x in kw['excD'].replace(':', ',').split(',')] if kw.get('excD') else Ds[-1:]
    lat = ed.kagome_cylinder(rings, c); model = ed.Model(lat); mid = 4*((model.n//2)//4); assert mid >= 4 and mid+4 < model.n, 'more rings needed'
    cell = umps.Cell(ed, model, [0, 1, 2, 3]); nsp = sum(cell.nspin); psi = None; res = dict(lattice=lat.name, c=c, rings_of_the_finite_cylinder=rings, spins_per_cell=nsp, stages=[]); T0 = time.perf_counter()
    print(f'{lat.name}: sector sizes from its bonds {mid} ... {mid+3}; unit cell of {nsp} spins', flush=True)
    for D in Ds:
        t0 = time.perf_counter(); E, eng, info = ed.ground_state(model, D, K=0, seed=0); tf = time.perf_counter()-t0
        dims = [sym_dims(umps.dims_from_finite(eng, mid+a), c, int(lat.offset[mid+a]) % 2) for a in range(4)]; del eng
        t1 = time.perf_counter(); cands = []; log = print if '-v' in sys.argv else None
        if psi is not None:                                            # the state of the stage before, enlarged
            g = copy.deepcopy(psi); g.grow(dims); g.vumps(tol=tol, maxit=maxit, log=log); cands.append(('grown', g))
            print(f'  D = {D}, grown from the stage before: energy per spin {g.e/nsp:.9f}, error {g.history[-1]["error"]:.1e} after {len(g.history)} iterations', flush=True)
        if psi is None or cands[0][1].history[-1]['error'] > 10*tol or starts:
            for seed in range(1, (starts or 3)+1):                     # random starts: a grown state that changes its pattern can fail to converge
                cand = umps.Uniform.random(cell, dims, seed=seed); cand.vumps(tol=tol, maxit=maxit, log=log); cands.append((f'random {seed}', cand))
                print(f'  D = {D}, random start {seed}: energy per spin {cand.e/nsp:.9f}, error {cand.history[-1]["error"]:.1e} after {len(cand.history)} iterations', flush=True)
        good = [x for x in cands if x[1].history[-1]['error'] <= 10*tol]; origin, psi_new = min(good, key=lambda x: x[1].e) if good else min(cands, key=lambda x: x[1].history[-1]['error'])
        converged = bool(good); psi = psi_new; tv = time.perf_counter()-t1
        cls, eb = bond_classes(psi, model); st = dict(D=D, converged=converged, start=origin, candidates=[dict(start=n_, E_per_spin=x.e/nsp, error=x.history[-1]['error'], iterations=len(x.history)) for n_, x in cands], bond_dimensions=[sum(d.values()) for d in psi.dims], sectors=[len([1 for v in d.values() if v]) for d in psi.dims], E_per_spin=psi.e/nsp, E_per_spin_from_bonds=eb, classes=cls,
                                                    iterations=len(psi.history), error=psi.history[-1]['error'], eL_minus_eR=psi.env_info['eL']-psi.env_info['eR'], seconds_finite=tf, seconds_vumps=tv, seconds_total=time.perf_counter()-T0,
                                                    finite_energy=float(E), peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform == 'darwin' else 2**20), excitations=[])
        print(f'D = {D}' + ('' if converged else ' NOT CONVERGED (kept for the record, not used further)') + f' [{origin}]: bond dimensions {st["bond_dimensions"]} in {st["sectors"]} sectors; energy per spin {st["E_per_spin"]:.9f} (from the bond classes {eb:.9f}); {st["iterations"]} iterations, error {st["error"]:.1e}; '
              f'finite cylinder {tf:.0f} s, VUMPS {tv:.0f} s; peak memory {st["peak_rss_gb"]:.2f} GB', flush=True)
        print('   ' + '   '.join(f'{k}: {v:+.6f}' for k, v in cls.items()), flush=True)
        if D in excD and converged:
            exs = {}
            for K, pn in exc:
                if K not in exs:
                    t0 = time.perf_counter(); exs[K] = uexc.Excitation(psi, (1, K)); tsetup = time.perf_counter()-t0
                ex = exs[K]; t0 = time.perf_counter(); ex.residuals = []; w, _ = ex.lowest(pn*np.pi, k=nev, tol=1e-7); dt = time.perf_counter()-t0
                st['excitations'].append(dict(K=K, p_over_pi=pn, levels=[float(x) for x in w], parameters=ex.n, seconds=dt, applications=ex.info.get('applications'), worst_residual=max(ex.residuals) if ex.residuals else 0.0,
                                              screw_momenta_over_pi=[(pn/2 + K/c) % 2, (pn/2 + K/c + 1) % 2]))
                print(f'   S_z = +1, K = {K}, p = {pn:.4f} pi: ' + ', '.join(f'{x:.6f}' for x in w) + f'   ({ex.n} parameters, {dt:.0f} s, {ex.info.get("applications")} applications, worst linear residual {st["excitations"][-1]["worst_residual"]:.1e})', flush=True)
        res['stages'].append(st); json.dump(res, open(outp, 'w'), indent=1)
