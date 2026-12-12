"""Two-site DMRG for the momentum-conserving active-space Hamiltonian (CPU reference engine).

    eng = QCDMRG(model, n_up, n_down, q, order=None, penalty=0.0)   # penalty: + penalty S^2
    eng.init_random(M=8) / eng.init_determinants(dets, coeffs)
    E = eng.run([(64, 2, 1e-4), (256, 2, 1e-5), (256, 8)])           # (M, sweeps[, alpha]) stages, two-site sweeps
    eng.energy(), eng.s2(), eng.rdm1()                               # <H>, <S^2>, Delta k = 0 one-body density matrix

U(1)_up x U(1)_down x momentum: bond labels (n_up, n_down, k) of the left block, pruned to the sectors reachable from both
ends.  FP64 Davidson with the diagonal of the effective Hamiltonian as preconditioner; the truncation SVDs are LAPACK
dgesdd (dgesvd if it fails) on the OpenMP threads.  The loops over blocks run in kernels_cpu.c; Python keeps the offset
tables and the Davidson vectors.

Sweeps with alpha > 0 truncate with White's density-matrix correction (PRB 72, 180403 (2005)) in factored form: at the
middle cut of a split, rho' = rho + alpha Delta rho / Tr(Delta rho) with Delta rho = sum_b w_b (O_b Phi)(O_b Phi)^T over
the MPO channels b of that cut other than I and H (w = min(1, penalty) for T+ and T-, else 1), O_b the operator of the
left (left-to-right) or right (right-to-left) block in channel b and Phi Phi^T = rho the reduced density matrix of that
side (Phi = U S or V S from the SVD of theta).  The correction also has blocks for labels theta does not reach (labels
that only H couples to), so a label lost at two neighbouring cuts comes back within one sweep; alpha is the total weight
injected.  The eigenvectors of rho' become the new site tensor, the other site carries theta projected on them.
alpha = 0: plain SVD truncation.  Each split also logs eta = the share of Tr(Delta rho) in labels left with no state (the
sticking diagnostic; also at alpha = 0 while `eta` is on) and the five largest such labels.
"""
import copy
import ctypes
import os

import numpy as np

import edc
from edc.dmrg.layer import one_thread_blas, _threads, _blas_controller

from .bond import Space, SiteLayout, ThetaLayout, EnvLayout, SplitLayout, excl, group_offsets
from .model import orbital_order, build_mpo, Momentum

_LIB = None


def _capsule(module, name):
    cap = module.__pyx_capi__[name]; api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p; api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p; api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))


def library():
    """The compiled kernels (cached), with scipy's BLAS/LAPACK and the thread count of edc.dmrg.layer."""
    global _LIB
    if _LIB is None:
        import scipy.linalg.cython_blas as cb
        import scipy.linalg.cython_lapack as cl
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kernels_cpu.c')).read()
        lib, _, _ = edc.compile_source(src, 'qcdmrg')
        V, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        sig = dict(set_lapack=[V, V, V, V], set_threads=[I], bad_count=[I],
                   grow_left=[I, I, I] + [V]*17, grow_right=[I, I, I] + [V]*16,
                   heff_x=[I, I] + [V]*7 + [I64, V, V], heff_y=[I, I, I] + [V]*17,
                   heff_diag=[I, I, I] + [V]*17, form_theta=[I] + [V]*12,
                   copy_sub=[I64] + [V]*11, rmul_blocks=[I64] + [V]*9, batch_svd=[I] + [V]*10,
                   pert_acc=[I, I, I] + [V]*8 + [I] + [V]*4 + [I] + [V]*10,
                   gemm_blocks=[I64, I, I, V, V, V, ctypes.c_double, V, V, V, V, ctypes.c_double] + [V]*5,
                   batch_eigh=[I] + [V]*5 + [I], csort=[I64, V, I64, V, V], group_off=[I64, V, V, I64, V, V],
                   env_layout=[I, I] + [V]*5 + [I64]*3 + [V]*6, block_order=[I, I, V, V, V, I, V, V],
                   fold_pairs=[I64, V, I] + [V]*9)
        for name, args in sig.items():
            getattr(lib, name).argtypes = args; getattr(lib, name).restype = None
        lib.bad_count.restype = ctypes.c_longlong
        lib.batch_svd.restype = ctypes.c_int
        lib.batch_eigh.restype = ctypes.c_int
        for name in ('env_layout', 'block_order', 'fold_pairs'):
            getattr(lib, name).restype = ctypes.c_int64
        lib.set_lapack(_capsule(cb, 'dgemm'), _capsule(cl, 'dgesdd'), _capsule(cl, 'dgesvd'), _capsule(cl, 'dsyevd'))
        nt = _threads()
        if nt > 1 and not _blas_controller() and os.environ.get('OPENBLAS_NUM_THREADS') != '1':
            nt = 1                                                   # BLAS threads cannot be held at one
        lib.set_threads(nt)
        _LIB = lib
    return _LIB


def lexsort(keys, ranges):
    """np.lexsort(keys) (the last key is the primary one) for non-negative integer keys below `ranges`, by stable
    counting-sort passes in C: O(n) per key."""
    lib = library()
    n = len(keys[0])
    perm, out = np.arange(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    for k, r in zip(keys, ranges):
        k = np.ascontiguousarray(k, dtype=np.int64)
        lib.csort(n, _p(k), int(r), _p(perm), _p(out))
        perm, out = out, perm
    return perm


def _p(a):
    return a.ctypes.data


def _i64(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def copy_blocks(lib, src, dst, so, sld, do, dld, rows, cols, rs=None, cs=None, scale=None):
    n = len(so)
    if n == 0:
        return
    neg = np.full(n, -1, dtype=np.int64)
    rs = neg if rs is None else _i64(rs); cs = neg if cs is None else _i64(cs)
    scale = np.zeros(1) if scale is None else np.ascontiguousarray(scale, dtype=np.float64)
    a = [_i64(x) for x in (so, sld, do, dld, rows, cols)]
    lib.copy_sub(n, *[_p(x) for x in a], _p(rs), _p(cs), _p(scale), _p(src), _p(dst))


def gemm_blocks(lib, ta, tb, m, n, k, A, aoff, lda, B, boff, ldb, C, coff, ldc, alpha=1.0, beta=0.0):
    """C_i = alpha op(A_i) op(B_i) + beta C_i for row-major blocks (op(A_i) m_i x k_i)."""
    if len(m) == 0:
        return
    a = [_i64(x) for x in (m, n, k, aoff, lda, boff, ldb, coff, ldc)]
    with one_thread_blas():
        lib.gemm_blocks(len(m), int(ta), int(tb), _p(a[0]), _p(a[1]), _p(a[2]), float(alpha), _p(a[3]), _p(a[4]), _p(a[5]),
                        _p(a[6]), float(beta), _p(a[7]), _p(a[8]), _p(A), _p(B), _p(C))


class Env:
    def __init__(self, layout, data):
        self.lay, self.data = layout, data


class Heff2:
    """Combined two-site MPO terms of sites p, p+1 grouped by output pair and output channel b."""

    def __init__(self, W1, W2):
        o1 = np.argsort(W1.b, kind='stable'); o2 = np.argsort(W2.a, kind='stable')
        b1 = W1.b[o1]; a2 = W2.a[o2]
        nc = W1.nb
        p1 = np.searchsorted(b1, np.arange(nc+1)); p2 = np.searchsorted(a2, np.arange(nc+1))
        A, B, SP, SI, C = [], [], [], [], []
        for c in range(nc):
            i1 = o1[p1[c]:p1[c+1]]; i2 = o2[p2[c]:p2[c+1]]
            if len(i1) == 0 or len(i2) == 0:
                continue
            x1 = np.repeat(i1, len(i2)); x2 = np.tile(i2, len(i1))
            A.append(W1.a[x1]); B.append(W2.b[x2])
            SP.append(4*W1.so[x1]+W2.so[x2]); SI.append(4*W1.si[x1]+W2.si[x2])
            C.append(W1.val[x1]*W2.val[x2])
        A, B, SP, SI, C = (np.concatenate(x) if x else np.zeros(0) for x in (A, B, SP, SI, C))
        A, B, SP, SI = (x.astype(np.int64) for x in (A, B, SP, SI))
        na = W1.na
        key = ((SP*W2.nb + B)*na + A)*16 + SI
        u, inv = np.unique(key, return_inverse=True)
        cs = np.bincount(inv.ravel(), weights=C, minlength=len(u))
        keep = cs != 0.0
        u, cs = u[keep], cs[keep]
        si = u % 16; rest = u // 16; a = rest % na; rest //= na; b = rest % W2.nb; sp = rest // W2.nb
        gkey = sp*W2.nb + b                                         # sorted already (u is sorted)
        gu, gstart = np.unique(gkey, return_index=True)
        self.gb = _i32(gu % W2.nb)
        self.gptr = _i64(np.append(gstart, len(u)))
        self.pptr = _i64(np.searchsorted(gu // W2.nb, np.arange(17)))
        self.ga, self.gs, self.gc = _i32(a), _i32(si), np.ascontiguousarray(cs)
        self.nterms = len(u)


def pulse_verdict3(drop, eps_kappa, etol, dnf=0.0, dS2=0.0, branch_tol=0.05):
    """The three-way verdict of QCDMRG.pulse: eps = max(eps_kappa, etol) (eps_kappa = kappa disc_sum, etol the closing
    tolerance of the pulse); BRANCH_JUMP if dnf >= branch_tol or |dS2| >= 0.1 or drop > 10 eps, CONVERGED if drop <= 2 eps,
    SLOW_BASIS otherwise.  Returns (verdict, eps)."""
    eps = max(float(eps_kappa), float(etol))
    if dnf >= branch_tol or abs(dS2) >= 0.1 or drop > 10.0*eps:
        return 'BRANCH_JUMP', eps
    if drop <= 2.0*eps:
        return 'CONVERGED', eps
    return 'SLOW_BASIS', eps


def momentum_map(mom, spec):
    """(phi, bar) for the mom_map of QCDMRG: phi[k] the image of every flat label of mom in the group bar (phi None and
    bar = mom for spec None).  Checks phi(a + b) = phi(a) + phi(b) on all pairs."""
    if spec is None:
        return None, mom
    if isinstance(spec, str):
        if spec == 'trivial':
            bar, phi = Momentum((1,)), np.zeros(mom.n, dtype=np.int64)
        elif spec == 'kx':
            bar = Momentum(mom.shape[:1])
            phi = np.asarray(np.unravel_index(np.arange(mom.n), mom.shape)[0], dtype=np.int64)
        else:
            raise ValueError(f'mom_map {spec!r}: None, trivial, kx or (shape, phi)')
    else:
        shape, phi = spec
        bar, phi = Momentum(shape), np.asarray(phi, dtype=np.int64).copy()
    if phi.shape != (mom.n,) or phi.min() < 0 or phi.max() >= bar.n:
        raise ValueError('mom_map: phi needs one label of the quotient group for every label of the model\'s group')
    if not np.array_equal(phi[mom.add], bar.add[phi[:, None], phi[None, :]]):
        raise ValueError('mom_map: phi is not a homomorphism')
    return phi, bar


class QCDMRG:
    def __init__(self, model, n_up, n_down, q, order=None, penalty=0.0, seed=0, floor=False, eta=False, multiplet=1e-8,
                 white_floor=1e-11, svd_floor=1e-11, phi_cut=1e-4, mom_map=None):
        """mom_map: label the bonds by a quotient of the model's momentum group instead of the group itself (the MPO keeps
        the model's momentum structure; only the charges it shows to the bonds are mapped).  None: the model's group.
        'trivial': no momentum label, (n_up, n_down) only, and q is ignored: the state is the lowest of all total
        momenta.  'kx': the first factor of the grid only.  (shape, phi): a group Momentum(shape) and phi[k] the image of
        every flat label k of the model's group; phi must be a homomorphism (checked).  q is a label of the model's group
        and is mapped by phi.
        phi_cut: White's correction Delta rho is built from the source factor Phi = U S (or S V^T) cut to the singular
        values above phi_cut x the largest of the split (rho' = Phi Phi^T + alpha Delta rho keeps the whole Phi; Delta rho
        enters with alpha <= 1e-3, so the cut changes rho' by less than alpha phi_cut^2 relative); 0: the whole Phi.
        floor: keep one state of every label at a split while the labels fit in M (off by default; each time it acts
        it is counted in the sweep log).  eta: compute White's correction at alpha = 0 too, for the sticking
        diagnostic (off by default: at alpha = 0 the correction is not used, and computing it costs as much as the
        alpha > 0 split).  multiplet > 0 (default 1e-8): never cut inside a group of weights equal within that relative
        tolerance (the states whose weight is at least (1 - multiplet) times the smallest kept one are kept too, so a
        split may keep a few more than M; the sweep log counts them).  The reduced density matrix of an SU(2)-symmetric
        state is degenerate in multiplets spread over several (n_up, n_down) labels: a cut inside one breaks the spin
        symmetry, and which of the equal weights is kept depends on rounding (CPU and GPU then differ).  0: plain top M.
        white_floor: with White's correction keep only eigenvalues of rho' above white_floor x the largest eigenvalue of
        the same label (dsyevd gives a block's eigenvalues to about n eps x its largest, and the eigenvectors of
        eigenvalues near that are arbitrary: kept, they enter the next site tensor as rounding-dependent basis states).
        svd_floor: the same for the plain SVD split, on the singular values relative to the largest of the same label
        (about 1e5 above the SVD rounding).  Both floors are per label: a label whose whole weight is small keeps its
        leading states (a floor relative to the whole cut drops such labels, and alpha = 0 sweeps cannot bring them
        back).  The global cut (relative to the largest of the cut) applies as well.  Both act only while a bond is
        below M, when they and not M end the selection.  Every split
        logs the relative gap (w_last kept - w_first dropped) / w_last kept at the M boundary."""
        self.model = model
        # a model may bring its own chain orders, MPO and branch observable (edc.qcdmrg.lattice); decided once here
        self._own_order = hasattr(model, 'orbital_order')
        self._own_mpo = hasattr(model, 'build_mpo')
        self._own_branch = hasattr(model, 'branch_obs')
        self._branch_tol = float(getattr(model, 'branch_tol', 0.05))
        if isinstance(order, str):
            order = model.orbital_order(order) if self._own_order else orbital_order(model, order)
        self.order = np.arange(model.K) if order is None else np.asarray(order, dtype=np.int64)
        self.K = K = model.K
        self._kmap, mom = momentum_map(model.mom, mom_map)
        self.kp_site = model.kp[self.order] if self._kmap is None else self._kmap[model.kp[self.order]]
        self.space = Space(mom, n_up, n_down, q if self._kmap is None else int(self._kmap[q]), self.kp_site)
        self.sz = 0.5*(n_up-n_down)
        self.lib = library()
        self.set_penalty(penalty)
        self.rng = np.random.default_rng(seed)
        self.T = None
        self.log = []
        self.floor, self.eta, self.multiplet, self.white_floor = bool(floor), bool(eta), float(multiplet), float(white_floor)
        self.svd_floor = float(svd_floor)
        self.phi_cut = float(phi_cut)
        self.floor_hits = 0
        self._diag = []
        self._discs = []
        self._steps = []
        self.R = None

    def _build_mpo(self, **kw):
        """The MPO of the model on this chain: the model's own build_mpo(order, **kw) if it has one, else
        edc.qcdmrg.model.build_mpo(model, order, **kw)."""
        mpo = self.model.build_mpo(self.order, **kw) if self._own_mpo else build_mpo(self.model, self.order, **kw)
        if self._kmap is not None:                                       # the momentum charges as the bonds see them
            mpo.q = [np.column_stack([q[:, :2], self._kmap[q[:, 2]]]).astype(np.int64).reshape(-1, 3) for q in mpo.q]
        return mpo

    def _branch_obs(self):
        """The observable of the pulse test's branch check: the model's branch_obs(eng) (lattice models: a coarse-grained
        density) if it has one, else n_f(k) from rdm1()."""
        if self._own_branch:
            return np.asarray(self.model.branch_obs(self), dtype=np.float64)
        return self.rdm1()[1]

    def set_penalty(self, penalty):
        """The MPO of H + penalty S^2 (penalty (T- T+ + S_z (S_z + 1))), rebuilt from the model as it is now (e.g. after a
        change of eps_col); drops everything built from the previous MPO, including the H and 1-RDM MPOs that energy() and
        rdm1() cache."""
        self.penalty = float(penalty)
        self.mpo = self._build_mpo(h=1.0, s2=self.penalty, s2_const=self.penalty*self.sz*(self.sz+1))
        self.__dict__.pop('_h_mpo', None)
        self.__dict__.pop('_rdm_mpo', None)
        self._heff = {}
        self._chw = {}
        self.R = None

    # ---------------------------------------------------------------- MPS storage
    def _layout(self, p):
        return SiteLayout(self.bonds[p], self.bonds[p+1], self.space.sq[p])

    def init_random(self, M=8):
        """A random MPS with every reachable label, dimension min(M, the Hilbert-space bound), right-canonicalized."""
        sp = self.space
        self.bonds = [sp.bond(sp.allowed[c], np.minimum(M, sp.cap[c]).astype(np.int64)) for c in range(self.K+1)]
        self.lays = [self._layout(p) for p in range(self.K)]
        self.T = [self.rng.standard_normal(lay.size) for lay in self.lays]
        self.canonicalize()

    def init_determinants(self, dets, coeffs=None, mix=0.0, M=4):
        """The MPS of sum_i c_i |det_i>, det_i = (up orbitals, down orbitals) with |det> = prod over orbitals in index
        order of (c+_up)^n (c+_down)^n |0>; plus mix times a random MPS (bond dimension M) to open every sector."""
        K = self.K
        pos = np.empty(K, dtype=np.int64); pos[self.order] = np.arange(K)
        coeffs = np.ones(len(dets)) if coeffs is None else np.asarray(coeffs, dtype=np.float64)
        S = np.zeros((len(dets), K), dtype=np.int64); sign = np.ones(len(dets))
        for i, (up, dn) in enumerate(dets):
            up = np.asarray(sorted(up), dtype=np.int64); dn = np.asarray(sorted(dn), dtype=np.int64)
            assert len(up) == self.space.Nu and len(dn) == self.space.Nd
            S[i, pos[up]] += 1; S[i, pos[dn]] += 2
            modes = np.concatenate([2*up, 2*dn+1]); o = np.argsort(modes); modes = modes[o]
            key = 2*pos[modes // 2] + modes % 2                       # the same modes in chain order
            inv = int(np.sum(np.triu(key[:, None] > key[None, :], 1)))   # inversions: orbital order -> chain order
            sign[i] = -1.0 if inv % 2 else 1.0
        bonds, T = self._trie(S, coeffs*sign)
        if mix:
            self.init_random(M)
            bonds, T = self._sum(bonds, T, self.bonds, self.T, mix)
        self.bonds = bonds
        self.lays = [self._layout(p) for p in range(K)]
        self.T = T
        self.canonicalize()

    def det_signs(self, occ_up, occ_dn, convention='interleaved'):
        """Chain configurations (ndet, K; local states 0, u, d, ud = 0..3) and signs of determinants given as occupation
        arrays occ_up, occ_dn (ndet, K, orbital index).  convention 'interleaved': |det> = prod over orbitals in index
        order of (c+_up)^n (c+_down)^n |0> (as init_determinants); 'up_then_down': all c+_up in orbital order, then all
        c+_down in orbital order.  The signs bring the determinant to the chain order of the MPS.  Matrix operations over
        the determinants, no loop over them."""
        K = self.K
        up = np.asarray(occ_up, dtype=bool); dn = np.asarray(occ_dn, dtype=bool)
        assert up.shape == dn.shape and up.shape[1] == K
        assert np.all(up.sum(1) == self.space.Nu) and np.all(dn.sum(1) == self.space.Nd), 'a determinant has the wrong N'
        inv = np.zeros(len(up), dtype=np.int64)
        if convention == 'up_then_down':
            # to the interleaved order: every (up at a, down at b) with a > b is one transposition
            above = np.cumsum(up[:, ::-1], axis=1)[:, ::-1]           # ups at orbitals >= b
            above = np.concatenate([above[:, 1:], np.zeros((len(up), 1), dtype=above.dtype)], axis=1)
            inv += np.sum(dn*above, axis=1)
        elif convention != 'interleaved':
            raise ValueError(f'unknown determinant convention {convention!r}')
        pos = np.empty(K, dtype=np.int64); pos[self.order] = np.arange(K)
        O = np.empty((len(up), 2*K)); O[:, 0::2] = up; O[:, 1::2] = dn  # modes 2 orbital + spin
        m = np.arange(2*K); cp = 2*pos[m // 2] + m % 2                   # chain position of every mode
        mask = (m[:, None] < m[None, :]) & (cp[:, None] > cp[None, :])
        inv += np.rint(np.sum((O @ mask)*O, axis=1)).astype(np.int64)   # orbital order -> chain order
        S = (up[:, self.order].astype(np.int64) + 2*dn[:, self.order].astype(np.int64))
        return S, np.where(inv % 2, -1.0, 1.0)

    def init_sci(self, occ_up, occ_dn, coeffs, M, batch=256, M_work=None, convention='interleaved', cut=1e-14):
        """The MPS of sum_i c_i |det_i> (a selected-CI vector) compressed to bond dimension M: the determinants are
        added batch by batch (the exact prefix-tree MPS of each batch, a direct sum with the running MPS, then an SVD
        compression to M_work = 2 M by default), and the result is compressed to M.  Ends right-canonical at center 0.
        Returns dict(ndet, batches, disc_sum = the summed discarded weights of all compressions, disc_final = those of the
        last one, max bond before the last compression)."""
        S, sign = self.det_signs(occ_up, occ_dn, convention)
        c = np.asarray(coeffs, dtype=np.float64)*sign
        M_work = 2*M if M_work is None else int(M_work)
        acc, scale, disc_sum, nb = None, 1.0, 0.0, 0
        for i in range(0, len(S), batch):
            bonds, T = self._trie(S[i:i+batch], c[i:i+batch])
            if acc is not None:
                bonds, T = self._sum(acc[0], acc[1], bonds, T, 1.0/scale)
            self.bonds, self.T = bonds, T
            self.lays = [self._layout(p) for p in range(self.K)]
            scale *= self.canonicalize()
            disc_sum += sum(self._compress(M_work, cut))
            acc, nb = (self.bonds, self.T), nb + 1
        wide = int(max(b.dims.sum() for b in self.bonds))
        last = self._compress(M, cut)
        disc_sum += sum(last)
        return dict(ndet=len(S), batches=nb, disc_sum=disc_sum, disc_final=float(sum(last)), bond_before=wide,
                    bond=int(max(b.dims.sum() for b in self.bonds)))

    def _compress(self, M, cut=1e-14):
        """SVD compression of a right-canonical MPS (center 0) to at most M states per cut, left to right (the plain
        split of the sweeps without a solve), then right-canonical again.  Returns the discarded weight of every cut."""
        assert self.center == 0
        self._diag, self._discs = [], []
        for p in range(self.K-1):
            th, x = self._theta(p)
            self._split(p, th, x, M, cut, True)
        self.center = self.K-1
        discs = list(self._discs)
        self.canonicalize()
        return discs

    def _trie(self, S, c):
        """Left-prefix MPS of the configurations S (ndet, K) with amplitudes c (last site carries the amplitudes)."""
        sp, K = self.space, self.K
        codes = [np.array([sp.code(0, 0, 0)])]; pid = [np.zeros(len(S), dtype=np.int64)]
        within = [np.zeros(1, dtype=np.int64)]; labof = [np.zeros(1, dtype=np.int64)]
        nu = np.zeros(len(S), dtype=np.int64); nd = nu.copy(); k = nu.copy()
        for p in range(K):
            s = S[:, p]; sq = sp.sq[p]
            nu = nu + sq[s, 0]; nd = nd + sq[s, 1]; k = sp.mom.add[k, sq[s, 2]]
            if p < K-1:
                u, ids = np.unique(S[:, :p+1], axis=0, return_inverse=True)
                ids = ids.ravel()
                lab = sp.code(nu, nd, k)
                pl = np.zeros(len(u), dtype=np.int64); pl[ids] = lab
            else:
                ids = np.zeros(len(S), dtype=np.int64); pl = np.array([sp.code(sp.Nu, sp.Nd, sp.q)])
                assert np.all(sp.code(nu, nd, k) == pl[0]), 'a determinant is outside the sector'
            ul, li = np.unique(pl, return_inverse=True)
            li = li.ravel()
            w, _ = group_offsets(li, np.ones(len(li)), len(ul))       # index of each prefix inside its label
            codes.append(ul); pid.append(ids); within.append(w); labof.append(li)
        bonds = [sp.bond(codes[c], np.bincount(labof[c], minlength=len(codes[c]))) for c in range(K+1)]
        T = []
        for p in range(K):
            lay = SiteLayout(bonds[p], bonds[p+1], sp.sq[p])
            data = np.zeros(lay.size)
            lprefix = pid[p]; rprefix = pid[p+1]
            bl = bonds[p].table[codes[p][labof[p][lprefix]]]
            br = bonds[p+1].table[codes[p+1][labof[p+1][rprefix]]]
            s = S[:, p]
            off = lay.off[bl*4+s]
            assert np.all(off >= 0) and np.all(lay.right[bl*4+s] == br)
            idx = off + within[p][lprefix]*bonds[p+1].dims[br] + within[p+1][rprefix]
            val = c if p == K-1 else np.ones(len(S))
            if p == K-1:
                np.add.at(data, idx, val)
            else:
                data[idx] = 1.0
            T.append(data)
        return bonds, T

    def _sum(self, b1, T1, b2, T2, w2):
        """MPS of psi1 + w2 psi2 (direct sum of the bond spaces)."""
        sp, K, lib = self.space, self.K, self.lib
        bonds = []
        for c in range(K+1):
            codes = np.union1d(b1[c].codes, b2[c].codes)
            if c in (0, K):
                dims = np.ones(len(codes), dtype=np.int64)
            else:
                d1 = np.zeros(len(codes), dtype=np.int64); d2 = d1.copy()
                d1[np.searchsorted(codes, b1[c].codes)] = b1[c].dims; d2[np.searchsorted(codes, b2[c].codes)] = b2[c].dims
                dims = d1 + d2
            bonds.append(sp.bond(codes, dims))
        T = []
        for p in range(K):
            lay = SiteLayout(bonds[p], bonds[p+1], sp.sq[p]); data = np.zeros(lay.size)
            for which, (bb, TT) in enumerate(((b1, T1), (b2, T2))):
                ol = SiteLayout(bb[p], bb[p+1], sp.sq[p])
                blk = np.nonzero(ol.off >= 0)[0]
                l_old, s = blk // 4, blk % 4; r_old = ol.right[blk]
                l_new = bonds[p].table[bb[p].codes[l_old]]; r_new = bonds[p+1].table[bb[p+1].codes[r_old]]
                dl, dr = bb[p].dims[l_old], bb[p+1].dims[r_old]
                ro = np.zeros(len(blk), dtype=np.int64); co = ro.copy()
                if which == 1:
                    if p > 0:
                        ro = bonds[p].dims[l_new] - dl
                    if p < K-1:
                        co = bonds[p+1].dims[r_new] - dr
                src = TT[p] * (w2 if (which == 1 and p == 0) else 1.0)
                dst_off = lay.off[l_new*4+s]
                ldd = bonds[p+1].dims[r_new]
                copy_blocks(lib, np.ascontiguousarray(src), data, ol.off[blk], dr, dst_off + ro*ldd + co, ldd, dl, dr)
            T.append(data)
        return bonds, T

    def canonicalize(self, tol=1e-14):
        """Right-canonical form from the last site to site 1 (SVD per left label, U S absorbed to the left), then the norm
        of site 0 set to 1.  Labels whose rank is zero are removed."""
        lib, sp = self.lib, self.space
        for p in range(self.K-1, 0, -1):
            lay = self.lays[p]; bl, br = self.bonds[p], self.bonds[p+1]
            blk = np.nonzero(lay.off >= 0)[0]
            l, s = blk // 4, blk % 4; r = lay.right[blk]
            coloff, cols = self._group(l, br.dims[r], bl.n)
            rows = bl.dims.copy()
            pres = np.nonzero((rows > 0) & (cols > 0))[0]
            slot = np.full(bl.n, -1, dtype=np.int64); slot[pres] = np.arange(len(pres))
            m, c = rows[pres], cols[pres]; k = np.minimum(m, c)
            aoff, asz = excl(m*c); uoff, usz = excl(m*k); soff, ssz = excl(k); voff, vsz = excl(k*c)
            A = np.zeros(asz)
            copy_blocks(lib, self.T[p], A, lay.off[blk], br.dims[r], aoff[slot[l]] + coloff, c[slot[l]], bl.dims[l], br.dims[r])
            U, S, VT = np.zeros(usz), np.zeros(ssz), np.zeros(vsz)
            self._svd(m, c, aoff, A, uoff, U, soff, S, voff, VT)
            smax = S.max() if len(S) else 0.0
            kk = np.add.reduceat((S > tol*smax).astype(np.int64), soff) if len(S) else np.zeros(0, dtype=np.int64)
            kk = np.where(k > 0, kk, 0)
            newdims = np.zeros(bl.n, dtype=np.int64); newdims[pres] = kk
            nb = sp.bond(bl.codes, newdims)
            # new site p: rows of VT
            nlay = SiteLayout(nb, br, sp.sq[p]); nd = np.zeros(nlay.size)
            nblk = np.nonzero(nlay.off >= 0)[0]
            ln, sn = nblk // 4, nblk % 4; rn = nlay.right[nblk]
            lo = bl.table[nb.codes[ln]]                               # old index of the label
            oblk = lo*4+sn
            pos = np.searchsorted(blk, oblk)
            copy_blocks(lib, VT, nd, voff[slot[lo]] + coloff[pos], c[slot[lo]], nlay.off[nblk], br.dims[rn], nb.dims[ln], br.dims[rn])
            # U S (m x kk) per label, absorbed into site p-1
            US = np.zeros(int(np.sum(m*kk))); usoff, _ = excl(m*kk)
            copy_blocks(lib, U, US, uoff, k, usoff, kk, m, kk, cs=soff, scale=S)
            play = self.lays[p-1]; pl_ = self.bonds[p-1]
            nplay = SiteLayout(pl_, nb, sp.sq[p-1]); npd = np.zeros(nplay.size)
            qblk = np.nonzero(nplay.off >= 0)[0]
            lq, sq_ = qblk // 4, qblk % 4; rq = nplay.right[qblk]
            rold = bl.table[nb.codes[rq]]
            oo = play.off[lq*4+sq_]
            assert np.all(oo >= 0)
            n = len(qblk)
            if n:
                args = [_i64(x) for x in (oo, pl_.dims[lq], bl.dims[rold], usoff[slot[rold]], nb.dims[rq], nplay.off[qblk])]
                lib.rmul_blocks(n, *[_p(x) for x in args], _p(self.T[p-1]), _p(US), _p(npd))   # args keeps them alive
            self.bonds[p] = nb; self.lays[p] = nlay; self.T[p] = nd; self.lays[p-1] = nplay; self.T[p-1] = npd
        nrm = np.linalg.norm(self.T[0])
        self.T[0] /= nrm
        self.center = 0
        self.R = None                                                # the right environments are of the old tensors
        self._check()
        return nrm

    def _group(self, keys, sizes, nkeys):
        return group_offsets(keys, sizes, nkeys)

    def _svd(self, m, c, aoff, A, uoff, U, soff, S, voff, VT):
        m, c, aoff, uoff, soff, voff = (_i64(x) for x in (m, c, aoff, uoff, soff, voff))   # alive during the call
        with one_thread_blas():
            f = self.lib.batch_svd(len(m), _p(m), _p(c), _p(aoff), _p(A), _p(uoff), _p(U), _p(soff), _p(S), _p(voff), _p(VT))
        if f:
            raise np.linalg.LinAlgError(f'{f} SVDs did not converge')

    def _check(self):
        b = self.lib.bad_count(1)
        if b:
            raise RuntimeError(f'qcdmrg kernels: {b} structural mismatches')

    # ---------------------------------------------------------------- environments
    def _left0(self):
        lay = EnvLayout(self.bonds[0], self.mpo.q[0]); d = np.zeros(lay.size)
        d[lay.off[lay.off >= 0]] = 1.0                                # identity channel, vacuum label (1 x 1)
        return Env(lay, d)

    def _rightK(self, mpo):
        lay = EnvLayout(self.bonds[self.K], mpo.q[self.K]); d = np.zeros(lay.size)
        d[lay.off[lay.off >= 0]] = 1.0
        return Env(lay, d)

    def grow_left(self, L, p, mpo=None):
        mpo = self.mpo if mpo is None else mpo
        W, lay = mpo.W[p], self.lays[p]
        bl, br = self.bonds[p], self.bonds[p+1]
        N = EnvLayout(br, mpo.q[p+1]); d = np.zeros(N.size)
        ea, eso, esi, ew = W.dst
        with one_thread_blas():
            self.lib.grow_left(bl.n, br.n, W.nb, _p(lay.off), _p(lay.right), _p(lay.left), _p(bl.dims), _p(br.dims),
                               _p(L.lay.off), _p(L.lay.bra), _p(L.data), _p(W.dst_ptr), _p(ea), _p(eso), _p(esi), _p(ew),
                               _p(N.off), _p(N.bra), _p(d), _p(self.T[p]))
        self._check()
        return Env(N, d)

    def grow_right(self, R, p, mpo=None):
        mpo = self.mpo if mpo is None else mpo
        W, lay = mpo.W[p], self.lays[p]
        bl, br = self.bonds[p], self.bonds[p+1]
        N = EnvLayout(bl, mpo.q[p]); d = np.zeros(N.size)
        eb, eso, esi, ew = W.src
        with one_thread_blas():
            self.lib.grow_right(bl.n, br.n, W.na, _p(lay.off), _p(lay.right), _p(bl.dims), _p(br.dims),
                                _p(R.lay.off), _p(R.lay.bra), _p(R.data), _p(W.src_ptr), _p(eb), _p(eso), _p(esi), _p(ew),
                                _p(N.off), _p(N.bra), _p(d), _p(self.T[p]))
        self._check()
        return Env(N, d)

    def _heff2(self, p):
        if p not in self._heff:
            self._heff[p] = Heff2(self.mpo.W[p], self.mpo.W[p+1])
        return self._heff[p]

    # ---------------------------------------------------------------- two-site step
    def _theta(self, p):
        th = ThetaLayout(self.bonds[p], self.bonds[p+2], self.space.sq[p], self.space.sq[p+1])
        a, b = self.lays[p], self.lays[p+1]
        x = np.zeros(th.size)
        with one_thread_blas():
            self.lib.form_theta(th.nt, _p(th.off), _p(th.right), _p(self.bonds[p].dims), _p(self.bonds[p+1].dims),
                                _p(self.bonds[p+2].dims), _p(a.off), _p(a.right), _p(b.off), _p(b.right),
                                _p(self.T[p]), _p(self.T[p+1]), _p(x))
        self._check()
        return th, x

    def _operator(self, p, th, L, R):
        """matvec and diagonal of the two-site effective Hamiltonian at sites p, p+1."""
        lib, hf = self.lib, self._heff2(p)
        bl, br = self.bonds[p], self.bonds[p+2]
        na = self.mpo.W[p].na
        tl = np.repeat(np.arange(bl.n), 16)                          # left label of every theta block
        ok = (L.lay.off.reshape(na, bl.n)[:, tl] >= 0) & (th.off >= 0)[None, :]
        bra = L.lay.bra.reshape(na, bl.n)[:, tl]
        Xoff, Xsize = excl(np.where(ok, bl.dims[np.maximum(bra, 0)]*th.cols[None, :], 0))
        Xoff[~ok.ravel()] = -1
        X = np.empty(max(Xsize, 1))
        nt = th.nt

        def apply(v):
            v = np.ascontiguousarray(v); y = np.empty_like(v)
            with one_thread_blas():
                lib.heff_x(bl.n, nt, _p(th.off), _p(th.cols), _p(bl.dims), _p(L.lay.off), _p(L.lay.bra), _p(L.data),
                           _p(Xoff), na*nt, _p(X), _p(v))
                lib.heff_y(bl.n, br.n, nt, _p(th.off), _p(th.right), _p(bl.dims), _p(br.dims), _p(L.lay.inv),
                           _p(R.lay.inv), _p(R.lay.off), _p(R.data), _p(Xoff), _p(X), _p(hf.pptr), _p(hf.gb),
                           _p(hf.gptr), _p(hf.ga), _p(hf.gs), _p(hf.gc), _p(y))
            return y
        diag = np.empty(th.size)
        lib.heff_diag(bl.n, br.n, nt, _p(th.off), _p(th.right), _p(bl.dims), _p(br.dims), _p(L.lay.inv), _p(L.lay.off),
                      _p(L.data), _p(R.lay.inv), _p(R.lay.off), _p(R.data), _p(hf.pptr), _p(hf.gb), _p(hf.gptr),
                      _p(hf.ga), _p(hf.gs), _p(hf.gc), _p(diag))
        return apply, diag

    def _pack(self, th, x, sl):
        """theta as the matrices of the split (rows (l, s1), columns (s2, r)) of every present middle label."""
        bl, br = th.bl, th.br
        A = np.zeros(sl.asize)
        t = np.nonzero(th.off >= 0)[0]
        l, s1, s2 = t // 16, (t // 4) % 4, t % 4; r = th.right[t]
        m = sl.mrow[l*4+s1]
        assert np.all(m >= 0) and np.all(sl.mcol[r*4+s2] == m)
        slot = sl.slot[m]
        cols = sl.cols[sl.present][slot]
        copy_blocks(self.lib, x, A, th.off[t], br.dims[r], sl.aoff[slot] + sl.rowoff[l*4+s1]*cols + sl.coloff[r*4+s2], cols,
                    bl.dims[l], br.dims[r])
        return A

    def _channel_weights(self, c):
        """Weights of the channels of cut c in White's correction: 0 for I and H, min(1, penalty) for T+ and T-."""
        if c not in self._chw:
            w = [0.0 if k[0] in ('I', 'H') else (min(1.0, self.penalty) if k[0] in ('T+', 'T-') else 1.0)
                 for k in self.mpo.keys[c]]
            self._chw[c] = np.ascontiguousarray(w, dtype=np.float64)
        return self._chw[c]

    def _phi(self, sl, U, S, VT, to_right):
        """Source factors of White's correction for every present middle label: Phi = U S (rows x k, to_right) or
        Phi^T = S V^T (k x columns), so that Phi Phi^T is the reduced density matrix of that side.  Returns the offset
        (-1 if absent) and k of every middle label and the packed factors."""
        lib = self.lib
        r, c, k = sl.rows[sl.present], sl.cols[sl.present], sl.k
        phioff = np.full(sl.mid.n, -1, dtype=np.int64); phik = np.zeros(sl.mid.n, dtype=np.int64)
        phik[sl.present] = k
        if to_right:
            phi = np.zeros(max(sl.usize, 1))
            copy_blocks(lib, U, phi, sl.uoff, k, sl.uoff, k, r, k, cs=sl.soff, scale=S)
            phioff[sl.present] = sl.uoff
        else:
            phi = np.zeros(max(sl.vsize, 1))
            copy_blocks(lib, VT, phi, sl.voff, c, sl.voff, c, k, c, rs=sl.soff, scale=S)
            phioff[sl.present] = sl.voff
        return phioff, phik, phi

    def _phi_cut(self, sl, S, phioff, phik, phi, to_right):
        """The source factors of _phi with the columns (to_right; rows else) of singular values at or below phi_cut x the
        largest dropped (LAPACK sorts them, so the leading ones of every label stay); labels left with none get offset -1."""
        if self.phi_cut <= 0.0 or not len(S):
            return phioff, phik, phi
        pres = sl.present
        k = sl.k
        kc = np.add.reduceat((S > self.phi_cut*S.max()).astype(np.int64), sl.soff) if len(pres) else np.zeros(0, np.int64)
        kc = np.where(k > 0, kc, 0)
        if np.array_equal(kc, k):
            return phioff, phik, phi
        r, c = sl.rows[pres], sl.cols[pres]
        if to_right:                                                 # rows x k (ld k) -> rows x kc (ld kc)
            noff, size = excl(r*kc)
            out = np.zeros(max(size, 1))
            copy_blocks(self.lib, phi, out, phioff[pres], k, noff, kc, r, kc)
        else:                                                        # k x cols (ld cols) -> kc x cols
            noff, size = excl(kc*c)
            out = np.zeros(max(size, 1))
            copy_blocks(self.lib, phi, out, phioff[pres], c, noff, c, kc, c)
        poff = np.full(len(phioff), -1, dtype=np.int64); pk = np.zeros(len(phik), dtype=np.int64)
        poff[pres] = np.where(kc > 0, noff, -1); pk[pres] = kc
        return poff, pk, out

    def _delta_rho(self, p, th, sl, phioff, phik, phi, env, to_right):
        """Delta rho = sum_b w_b (O_b Phi)(O_b Phi)^T at the middle cut p+1 for every middle label with rows (to_right) or
        columns (else), with env = L[p] or R[p+2].  Returns the labels, the offsets of their n x n blocks, the blocks
        and their traces."""
        mid, c = sl.mid, p+1
        if to_right:
            W = self.mpo.W[p]; eptr = W.dst_ptr; ea, eso, esi, ew = W.dst
            bond, bmid, boff, msz = th.bl, sl.mrow, sl.rowoff, sl.rows
        else:
            W = self.mpo.W[p+1]; eptr = W.src_ptr; ea, eso, esi, ew = W.src
            bond, bmid, boff, msz = th.br, sl.mcol, sl.coloff, sl.cols
        chw = self._channel_weights(c)
        nch = len(chw)
        shift = _i32(mid.shift(self.mpo.q[c], -1))                 # (channel, label) -> label - charge(channel)
        outs = _i32(np.nonzero(msz > 0)[0])
        doff, dsize = excl(msz[outs]**2)
        bmid = _i32(bmid)
        flat = np.nonzero(bmid >= 0)[0]
        blist = _i32(flat[np.argsort(bmid[flat], kind='stable')])
        bptr = _i64(np.searchsorted(bmid[blist], np.arange(mid.n+1)))
        D = np.zeros(max(dsize, 1))
        boff, msz_, dims, phioff, phik = _i64(boff), _i64(msz), _i64(bond.dims), _i64(phioff), _i64(phik)
        with one_thread_blas():
            self.lib.pert_acc(bond.n, mid.n, len(outs), _p(outs), _p(doff), _p(msz_), _p(bptr), _p(blist), _p(boff),
                              _p(bmid), _p(dims), nch, _p(shift), _p(chw), _p(phioff), _p(phik), 0 if to_right else 1,
                              _p(phi), _p(eptr), _p(ea), _p(eso), _p(esi), _p(ew), _p(env.lay.off), _p(env.lay.inv),
                              _p(env.data), _p(D))
        self._check()
        n = msz[outs]
        tr = np.zeros(len(outs))
        if len(outs):
            idx = np.repeat(doff, n) + (np.arange(int(n.sum())) - np.repeat(excl(n)[0], n))*(np.repeat(n, n)+1)
            tr = np.add.reduceat(D[idx], excl(n)[0])
        return outs, doff, D, tr

    def _boundary(self, w, kept):
        """Keep the near-equal partners of the smallest kept weight (self.multiplet) and return the relative gap at the
        M boundary (1 if nothing was dropped)."""
        self._extra = 0
        if not kept.any() or kept.all():
            self._gap = 1.0
            return kept
        last = float(w[kept].min())
        if self.multiplet > 0.0:
            n0 = int(kept.sum())
            kept = kept | (w >= last*(1.0 - self.multiplet))
            self._extra = int(kept.sum()) - n0
            last = float(w[kept].min())
        drop = w[~kept]
        self._gap = (last - float(drop.max()))/last if len(drop) else 1.0
        return kept

    def _record(self, c, to_right, mid, outs, tr, kk, lam_min):
        """Sticking diagnostic of one split: eta = the share of Tr(Delta rho) in labels left with no state, and the five
        largest such labels ((n_up, n_down, k), share, share / smallest kept weight)."""
        T = float(tr.sum())
        miss = np.nonzero(kk == 0)[0]
        eta = float(tr[miss].sum()/T) if T > 0.0 else 0.0
        top = []
        if T > 0.0 and len(miss):
            o = miss[np.argsort(-tr[miss], kind='stable')][:5]
            nu, nd, k = self.space.decode(mid.codes[outs[o]])
            top = [(int(a), int(b), int(q), float(tr[i]/T), float(tr[i]/T/lam_min) if lam_min > 0 else float('inf'))
                   for a, b, q, i in zip(nu, nd, k, o)]
        self._diag.append(dict(cut=c, right=bool(to_right), eta=eta, top=top, gap=getattr(self, '_gap', 1.0), by_cut=getattr(self, '_by_cut', False),
                               extra=getattr(self, '_extra', 0)))

    def _split(self, p, th, x, M, cut, to_right, noise=0.0, alpha=0.0, env=None, keep=None):
        """Truncation at the cut between sites p and p+1: keep at most M states with weight above cut (relative to the
        largest).  alpha = 0: SVD of theta; to_right: site p = U, site p+1 = S V^T; else site p = U S, site p+1 = V^T.
        alpha > 0 (env = L[p] to_right, else R[p+2]): eigenvectors of White's corrected density matrix (module
        docstring).  noise > 0 adds a random vector of that norm to theta first.  keep (alpha = 0; one count per present
        middle label of SplitLayout): keep exactly the leading keep[i] singular vectors of label i instead (M and cut
        unused).  Returns the discarded weight."""
        lib, sp = self.lib, self.space
        if noise > 0.0:
            r = self.rng.standard_normal(x.size)
            x = x + noise*r/np.linalg.norm(r)
            x /= np.linalg.norm(x)
        mid = sp.full(p+1)
        sl = SplitLayout(th, mid)
        bl, br = th.bl, th.br
        A = self._pack(th, x, sl)
        pert = env is not None and (alpha > 0.0 or self.eta)
        Psi = A.copy() if alpha > 0.0 else None
        U, S, VT = np.zeros(sl.usize), np.zeros(sl.ssize), np.zeros(sl.vsize)
        rows_p, cols_p = sl.rows[sl.present], sl.cols[sl.present]
        self._svd(rows_p, cols_p, sl.aoff, A, sl.uoff, U, sl.soff, S, sl.voff, VT)
        if pert:
            phioff, phik, phi = self._phi(sl, U, S, VT, to_right)
            outs, doff, D, tr = self._delta_rho(p, th, sl, *self._phi_cut(sl, S, phioff, phik, phi, to_right), env, to_right)
        if alpha > 0.0:
            return self._split_white(p, th, sl, Psi, phioff, phik, phi, outs, doff, D, tr, M, cut, to_right, alpha)
        smax = S.max()
        which = np.repeat(np.arange(len(sl.present)), sl.k)
        # the global cut, and a floor relative to the largest singular value of the same label (LAPACK gives each block's
        # singular vectors to about eps times that block's largest value; below it they are rounding noise)
        thr = np.maximum(cut*smax, self.svd_floor*S[sl.soff][which]) if len(S) else S
        kept = np.zeros(len(S), dtype=bool)
        if keep is not None:
            kept = np.arange(len(S)) - sl.soff[which] < np.asarray(keep)[which]
            thr = np.zeros(len(S)); M = int(kept.sum())
        elif self.floor and len(sl.present) <= M:
            # one state per label even without weight (a label lost at two neighbouring cuts at once never comes back
            # in plain two-site DMRG); off by default, White's correction (alpha > 0) brings such labels back instead
            kept[sl.soff] = True
            self.floor_hits += 1
        if keep is None:
            o = np.argsort(-S, kind='stable')
            o = o[(S[o] > thr[o]) & ~kept[o]][:max(M - int(kept.sum()), 0)]
            kept[o] = True
        self._by_cut = int(np.sum((S > thr) | kept)) <= M
        kept = self._boundary(np.where(S > thr, S*S, 0.0), kept)
        norm2 = float(np.sum(S*S))
        disc = float(np.sum(S[~kept]**2))/norm2
        kk = np.bincount(which[kept], minlength=len(sl.present)).astype(np.int64)
        # kept values are the leading ones of each matrix (LAPACK sorts them)
        newdims = np.zeros(mid.n, dtype=np.int64); newdims[sl.present] = kk
        if pert:
            self._record(p+1, to_right, mid, outs, tr, newdims[outs], float(np.min(S[kept]**2))/norm2)
        else:
            self._diag.append(dict(cut=p+1, right=bool(to_right), eta=0.0, top=[], gap=self._gap, by_cut=self._by_cut,
                                   extra=self._extra))
        self._discs.append(disc)
        nb = sp.bond(mid.codes, newdims)
        S = S / np.sqrt(np.sum(S[kept]**2))                         # renormalize the kept part
        lay1 = SiteLayout(bl, nb, sp.sq[p]); lay2 = SiteLayout(nb, br, sp.sq[p+1])
        d1, d2 = np.zeros(lay1.size), np.zeros(lay2.size)
        b1 = np.nonzero(lay1.off >= 0)[0]; l1, q1 = b1 // 4, b1 % 4; m1 = mid.table[nb.codes[lay1.right[b1]]]; z1 = sl.slot[m1]
        b2 = np.nonzero(lay2.off >= 0)[0]; n2, q2 = b2 // 4, b2 % 4; r2 = lay2.right[b2]; m2 = mid.table[nb.codes[n2]]; z2 = sl.slot[m2]
        k1 = sl.k[z1]; k2 = sl.k[z2]
        copy_blocks(lib, U, d1, sl.uoff[z1] + sl.rowoff[l1*4+q1]*k1, k1, lay1.off[b1], nb.dims[lay1.right[b1]], bl.dims[l1],
                    nb.dims[lay1.right[b1]], cs=None if to_right else sl.soff[z1], scale=None if to_right else S)
        copy_blocks(lib, VT, d2, sl.voff[z2] + sl.coloff[r2*4+q2], sl.cols[sl.present][z2], lay2.off[b2], br.dims[r2],
                    nb.dims[n2], br.dims[r2], rs=sl.soff[z2] if to_right else None, scale=S if to_right else None)
        self.bonds[p+1] = nb; self.lays[p] = lay1; self.lays[p+1] = lay2; self.T[p] = d1; self.T[p+1] = d2
        return disc

    def _split_white(self, p, th, sl, Psi, phioff, phik, phi, outs, doff, D, tr, M, cut, to_right, alpha):
        """The alpha > 0 branch of _split: rho' = Phi Phi^T + alpha D / Tr(D) for every middle label with rows (to_right)
        or columns, eigenvectors by dsyevd, the leading M overall kept."""
        lib, sp, mid = self.lib, self.space, sl.mid
        bl, br = th.bl, th.br
        msz = sl.rows if to_right else sl.cols
        n = msz[outs]
        T = float(tr.sum())
        rho = D*(alpha/T) if T > 0.0 else np.zeros_like(D)
        pres = np.nonzero(phioff[outs] >= 0)[0]                      # outputs that theta reaches
        q = outs[pres]; kq = phik[q]
        if to_right:                                                 # Phi Phi^T, Phi rows x k
            gemm_blocks(lib, 0, 1, n[pres], n[pres], kq, phi, phioff[q], kq, phi, phioff[q], kq, rho, doff[pres], n[pres],
                        beta=1.0)
        else:                                                        # (Phi^T)^T Phi^T, Phi^T k x columns
            gemm_blocks(lib, 1, 0, n[pres], n[pres], kq, phi, phioff[q], n[pres], phi, phioff[q], n[pres], rho,
                        doff[pres], n[pres], beta=1.0)
        woff, wsize = excl(n)
        lam = np.zeros(max(wsize, 1))
        nn, oo, wo = _i64(n), _i64(doff), _i64(woff)
        with one_thread_blas():
            f = lib.batch_eigh(len(n), _p(nn), _p(oo), _p(rho), _p(wo), _p(lam), 0 if to_right else 1)
        if f:
            raise np.linalg.LinAlgError(f'{f} symmetric eigensolvers did not converge')
        lam = lam[:wsize]
        which = np.repeat(np.arange(len(outs)), n)
        kept = np.zeros(wsize, dtype=bool)
        if self.floor and len(outs) <= M:
            kept[woff] = True
            self.floor_hits += 1
        lmax = lam.max()
        # the global cut, and a floor relative to the largest eigenvalue of the same label (dsyevd gives each block's
        # eigenvalues to about n eps times its largest; eigenvectors of eigenvalues near that are rounding noise)
        thr = np.maximum(cut*lmax, self.white_floor*lam[woff][which])
        # at most cap states per label: the Hilbert-space bound of the label at this cut (the smaller of the two sides);
        # rho' lives on one side only, and alpha D gives it more nonzero eigenvalues than the other side has states
        thr[np.arange(wsize) - woff[which] >= self.space.cap[p+1][outs][which]] = np.inf
        o = np.argsort(-lam, kind='stable')
        o = o[(lam[o] > thr[o]) & ~kept[o]][:max(M - int(kept.sum()), 0)]
        kept[o] = True
        self._by_cut = int(np.sum((lam > thr) | kept)) <= M                  # the floors, not M, ended the selection
        kept = self._boundary(np.where(lam > thr, lam, 0.0), kept)
        kk = np.bincount(which[kept], minlength=len(outs)).astype(np.int64)
        lead = np.arange(wsize) - np.repeat(woff, n) < np.repeat(kk, n)
        assert np.array_equal(lead, kept), 'kept eigenvalues are not the leading ones of each block'
        pos = np.clip(lam, 0.0, None)
        disc = float(pos[~kept].sum()/pos.sum())
        self._record(p+1, to_right, mid, outs, tr, kk, float(lam[kept].min()/pos.sum()))
        self._discs.append(disc)
        newdims = np.zeros(mid.n, dtype=np.int64); newdims[outs] = kk
        nb = sp.bond(mid.codes, newdims)
        zof = np.full(mid.n, -1, dtype=np.int64); zof[outs] = np.arange(len(outs))
        # theta projected on the kept eigenvectors, for the labels theta reaches
        z = pres[kk[pres] > 0]; qz = outs[z]; slot = sl.slot[qz]; r, c, k = sl.rows[qz], sl.cols[qz], kk[z]
        if to_right:                                                 # C = E^T Psi (k x columns)
            coff, csize = excl(k*c)
            C = np.zeros(max(csize, 1))
            gemm_blocks(lib, 1, 0, k, c, r, rho, doff[z], r, Psi, sl.aoff[slot], c, C, coff, c)
        else:                                                        # C = Psi E (rows x k)
            coff, csize = excl(r*k)
            C = np.zeros(max(csize, 1))
            gemm_blocks(lib, 0, 1, r, k, c, Psi, sl.aoff[slot], c, rho, doff[z], c, C, coff, k)
        nrm = np.linalg.norm(C[:csize])
        assert nrm > 0.0, 'theta has no weight on the kept states'
        C /= nrm
        cof = np.full(mid.n, -1, dtype=np.int64); cof[qz] = coff
        lay1 = SiteLayout(bl, nb, sp.sq[p]); lay2 = SiteLayout(nb, br, sp.sq[p+1])
        d1, d2 = np.zeros(lay1.size), np.zeros(lay2.size)
        b1 = np.nonzero(lay1.off >= 0)[0]; l1, q1 = b1 // 4, b1 % 4; n1 = lay1.right[b1]; m1 = mid.table[nb.codes[n1]]
        b2 = np.nonzero(lay2.off >= 0)[0]; n2, q2 = b2 // 4, b2 % 4; r2 = lay2.right[b2]; m2 = mid.table[nb.codes[n2]]
        if to_right:                                                 # site p = E[:, :k], site p+1 = C
            e1 = doff[zof[m1]]; assert np.all(zof[m1] >= 0)
            copy_blocks(lib, rho, d1, e1 + sl.rowoff[l1*4+q1]*sl.rows[m1], sl.rows[m1], lay1.off[b1], nb.dims[n1],
                        bl.dims[l1], nb.dims[n1])
            assert np.all(cof[m2] >= 0)
            copy_blocks(lib, C, d2, cof[m2] + sl.coloff[r2*4+q2], sl.cols[m2], lay2.off[b2], br.dims[r2], nb.dims[n2],
                        br.dims[r2])
        else:                                                        # site p = C, site p+1 = E^T[:k]
            assert np.all(cof[m1] >= 0)
            copy_blocks(lib, C, d1, cof[m1] + sl.rowoff[l1*4+q1]*nb.dims[n1], nb.dims[n1], lay1.off[b1], nb.dims[n1],
                        bl.dims[l1], nb.dims[n1])
            e2 = doff[zof[m2]]; assert np.all(zof[m2] >= 0)
            copy_blocks(lib, rho, d2, e2 + sl.coloff[r2*4+q2], sl.cols[m2], lay2.off[b2], br.dims[r2], nb.dims[n2],
                        br.dims[r2])
        self.bonds[p+1] = nb; self.lays[p] = lay1; self.lays[p+1] = lay2; self.T[p] = d1; self.T[p+1] = d2
        return disc

    def _solve(self, p, L, R, tol, maxit):
        th, x = self._theta(p)
        apply, diag = self._operator(p, th, L, R)
        E, v, it, rn = davidson(apply, diag, x, tol=tol, maxit=maxit)
        self._check()
        self._res = max(self._res, rn); self._its = max(self._its, it)
        self._steps.append((int(p), float(E), int(it), float(rn), int(self.bonds[p+1].dims.sum())))
        return th, v, E, it

    def sweep(self, M, cut=1e-14, tol=1e-10, maxit=400, noise=0.0, alpha=0.0):
        """One left-to-right and one right-to-left two-site sweep (the center starts and ends at site 0); alpha > 0:
        White's correction at every split."""
        K = self.K
        assert self.center == 0
        if self.R is None:
            self._build_right()
        self._check_right()
        L = [None]*(K+1); L[0] = self._left0()
        Es, disc = [], 0.0
        self._res, self._its = 0.0, 0
        self._steps = []
        self._diag = []
        self._discs = []
        for p in range(K-1):
            th, v, E, _ = self._solve(p, L[p], self.R[p+2], tol, maxit)
            disc = max(disc, self._split(p, th, v, M, cut, True, noise, alpha, L[p]))
            L[p+1] = self.grow_left(L[p], p)
            Es.append(E)
        self.R = [None]*(K+1); self.R[K] = self._rightK(self.mpo)
        for p in range(K-2, -1, -1):
            th, v, E, _ = self._solve(p, L[p], self.R[p+2], tol, maxit)
            disc = max(disc, self._split(p, th, v, M, cut, False, noise, alpha, self.R[p+2]))
            self.R[p+1] = self.grow_right(self.R[p+2], p+1)
            Es.append(E)
        self.center = 0
        self.L = L
        self.disc_sum = float(sum(self._discs[K-1:]))
        return Es[-1], disc, Es

    def _check_right(self):
        """The right environments kept from the last sweep belong to the current bonds and MPO (they are dropped
        whenever the MPS or the MPO changes outside a sweep: canonicalize, init_*, set_penalty, invalidate)."""
        for p in range(2, self.K+1):
            b = self.R[p].lay.bond
            if not (np.array_equal(b.codes, self.bonds[p].codes) and np.array_equal(b.dims, self.bonds[p].dims)):
                raise RuntimeError(f'right environment {p} does not match bond {p}: call invalidate() after changing '
                                   'the MPS outside a sweep')

    def invalidate(self):
        """Drop the right environments (after changing the site tensors or bonds by hand, e.g. reading a checkpoint)."""
        self.R = None

    def _build_right(self):
        K = self.K
        self.R = [None]*(K+1); self.R[K] = self._rightK(self.mpo)
        for p in range(K-1, 0, -1):
            self.R[p] = self.grow_right(self.R[p+1], p)

    def run(self, schedule, etol=1e-12, cut=1e-14, tol=1e-10, verbose=False, maxit=400):
        """schedule: [(M, max sweeps[, alpha[, noise]]), ...] with alpha the weight of White's correction; a stage with
        alpha = noise = 0 stops early once a sweep changes E by less than etol.  End with alpha = 0 sweeps: E is the
        Davidson energy of the last step.  Every sweep appends to self.log: the energy, the largest discarded weight, the states kept beyond M for multiplets,
        the sticking diagnostic (eta_max over the splits, the split it came from and its top missing labels), the
        number of labels N_act and N_eff,2 = (sum m)^2 / sum m^2 of every cut, and how often the floor acted.  disc and
        disc_max are the largest discarded weight of the sweep's splits, disc_sum the sum over the cuts of its
        right-to-left half.  The right environments of the last sweep are kept between calls."""
        E = None
        for stage in schedule:
            M, nsw = stage[0], stage[1]
            alpha = stage[2] if len(stage) > 2 else 0.0
            noise = stage[3] if len(stage) > 3 else 0.0
            for i in range(nsw):
                hits = self.floor_hits
                Enew, disc, _ = self.sweep(M, cut=cut, tol=tol, maxit=maxit, noise=noise, alpha=alpha)
                worst = max(self._diag, key=lambda d: d['eta']) if self._diag else dict(eta=0.0, cut=-1, right=True, top=[])
                dims = [b.dims for b in self.bonds]
                self.log.append(dict(M=M, alpha=alpha, noise=noise, E=Enew, disc=disc, disc_max=disc,
                                     disc_sum=self.disc_sum, maxdim=int(max(d.max() for d in dims)),
                                     res=self._res, its=self._its, D=int(max(d.sum() for d in dims)),
                                     eta_max=worst['eta'], eta_cut=worst['cut'], eta_right=worst['right'], eta_top=worst['top'],
                                     n_act=[int(len(d)) for d in dims],
                                     n_eff2=[float(d.sum()**2/np.sum(d.astype(np.float64)**2)) for d in dims],
                                     floor_hits=self.floor_hits - hits,
                                     steps=list(getattr(self, '_steps', [])),
                                     cut_gap_min=min([d['gap'] for d in self._diag] + [1.0]),
                                     cut_gap_small=sum(1 for d in self._diag if d['gap'] < 1e-8),
                                     multiplet_extra=sum(d['extra'] for d in self._diag),
                                     multiplet_extra_max=max([d['extra'] for d in self._diag] + [0]),
                                     splits_by_cut=sum(1 for d in self._diag if d.get('by_cut'))))
                if verbose:
                    print(f'  M={M} alpha={alpha:.0e} sweep {i}: E={Enew:.14f} disc={disc:.2e} bond {self.log[-1]["D"]} '
                          f'eta_max {worst["eta"]:.2e} (cut {worst["cut"]}), states kept beyond M for multiplets '
                          f'{self.log[-1]["multiplet_extra"]} (max {self.log[-1]["multiplet_extra_max"]} at one split)', flush=True)
                done = alpha == 0.0 and noise == 0.0 and E is not None and abs(Enew-E) < etol
                E = Enew
                if done:
                    break
        self.E = E
        return E

    def pulse(self, M, alpha=1e-4, closing=8, etol=1e-12, cut=1e-14, tol=1e-10, maxit=400, c=50.0, converged=True,
              kappa=None, measure=False):
        """Perturbation pulse test of a converged alpha = 0 state: one sweep with alpha, then alpha = 0 sweeps until E
        changes by less than etol (at most `closing`).  With dE_last the change of the last sweep before the pulse and
        disc its largest discarded weight: STUCK if the drop exceeds max(10 dE_last, c disc) (without being stuck the
        pulse recovers at most the truncation error of this M, about 25-50 disc); BASIS if it exceeds 10 dE_last only
        (the fixed point at this M can still improve); OK otherwise; UNCONVERGED if the state before was not converged
        (converged=False).  Returns (and appends to self.pulses) E before and after, the drop, dE_last, disc, drop / disc
        and the verdict.
        measure: also <S^2> and n_f(k) before and after, dnf = sum_{k, s} |n_f,after - n_f,before| and dS2 (a model with
        branch_obs, e.g. edc.qcdmrg.lattice: its observable in place of n_f(k), the rung density n(x)).  kappa (the
        run's own slope E / disc_sum): the three-way verdict3 (pulse_verdict3) with eps = max(kappa disc_sum, etol)
        (disc_sum of the last sweep before; the floor etol, the closing tolerance, because a drop below it is not
        resolved, and at exact rank disc_sum = 0 would make any rounding-level drop a jump): BRANCH_JUMP if dnf >= tol or |dS2| >= 0.1 or drop > 10 eps (needs measure for dnf, dS2; tol = the
        model's branch_tol, 0.05 for n_f(k)), CONVERGED if drop <= 2 eps, SLOW_BASIS otherwise (the same branch, the
        basis of this M not relaxed)."""
        assert len(self.log) >= 2 and self.log[-1]['alpha'] == 0.0, 'the pulse test needs two alpha = 0 sweeps before it'
        E0, dE0, disc0 = self.log[-1]['E'], abs(self.log[-1]['E'] - self.log[-2]['E']), self.log[-1]['disc']
        dsum0 = self.log[-1].get('disc_sum', disc0)
        if measure:
            s20, nf0 = self.s2(), self._branch_obs()
        self.run([(M, 1, alpha)], cut=cut, tol=tol, maxit=maxit)
        E1 = self.run([(M, closing, 0.0)], etol=etol, cut=cut, tol=tol, maxit=maxit)
        drop = E0 - E1
        extra = {}
        if measure:
            s21, nf1 = self.s2(), self._branch_obs()
            extra.update(S2_before=s20, S2_after=s21, dS2=s21 - s20, dnf=float(np.sum(np.abs(nf1 - nf0))))
        if kappa is not None:
            eps_k = float(kappa)*dsum0
            v3, eps = pulse_verdict3(drop, eps_k, etol, extra.get('dnf', 0.0), extra.get('dS2', 0.0), self._branch_tol)
            extra.update(kappa=float(kappa), disc_sum=dsum0, eps_kappa=eps_k, eps_trunc=eps, verdict3=v3)
        if not converged:
            verdict = 'UNCONVERGED'
        elif drop > max(10.0*dE0, c*disc0, 1e-15):
            verdict = 'STUCK'
        elif drop > max(10.0*dE0, 1e-15):
            verdict = 'BASIS'
        else:
            verdict = 'OK'
        r = dict(M=M, alpha=alpha, E_before=E0, E_after=E1, drop=drop, dE_last=dE0, disc=disc0,
                 drop_over_disc=drop/disc0 if disc0 > 0 else float('inf'), c=c, verdict=verdict, stuck=verdict == 'STUCK',
                 **extra)
        if not hasattr(self, 'pulses'):
            self.pulses = []
        self.pulses.append(r)
        return r

    # ---------------------------------------------------------------- two-site variance
    def _var_right(self):
        """The right environments of the variance pass (built if missing)."""
        if self.R is None:
            self._build_right()

    def _var_tools(self):
        """The left boundary, the left growth and H_eff theta (host vector) of the variance pass."""
        def residual(p, th, x, L, R):
            apply, _ = self._operator(p, th, L, R)
            return apply(x)
        return self._left0(), self.grow_left, residual

    def variance(self):
        """Hubig, Haegeman and Schollwoeck's one- and two-site variances (PRB 97, 045125) of the MPS with respect to the
        MPO of the engine (H + penalty S^2): with Z_p = (H_eff - E) theta_p at the sites p, p+1 of a left-to-right pass
        (A_{<p} left-canonical, B_{>p} right-canonical), A_p and B_{p+1} the site tensors of theta_p = A_p C B_{p+1},
            Delta_1 = sum_{p<K-1} |(1 - A_p A_p^T) Z_p B_{p+1}^T|^2 + |A_{K-2}^T Z_{K-2}|^2,
            Delta_2 = sum_p |(1 - A_p A_p^T) Z_p (1 - B_{p+1}^T B_{p+1})|^2,
        both sums of squares (no cancellation against E^2).  A_p and B_{p+1} are taken from the SVD of theta_p per middle
        label (the leading D_m vectors, D_m the bond dimension there), so they span the MPS tensors' spaces when theta_p
        has full rank D_m.  The pass works on a copy of the MPS lists (the center moves by exact SVD splits); the engine's
        MPS, environments and logs are left as they were.  Returns (Delta_1, Delta_2)."""
        assert self.center == 0
        K, sp, lib = self.K, self.space, self.lib
        self._var_right()
        w = copy.copy(self)
        w.T, w.bonds, w.lays = list(self.T), list(self.bonds), list(self.lays)
        w._diag, w._discs = [], []
        w.svd_floor, w.multiplet, w.floor = 0.0, 0.0, False             # the center moves by the exact splits below
        L, grow, residual = w._var_tools()                              # bound to the copy
        d1 = d2 = 0.0
        for p in range(K-1):
            th, x = w._theta(p)
            y = residual(p, th, x, L, self.R[p+2])
            E = float(x @ y)/float(x @ x)
            z = y - E*x
            sl = SplitLayout(th, sp.full(p+1))
            X, Z = w._pack(th, x, sl), w._pack(th, z, sl)
            rows, cols, k = sl.rows[sl.present], sl.cols[sl.present], sl.k
            U, S, VT = np.zeros(sl.usize), np.zeros(sl.ssize), np.zeros(sl.vsize)
            w._svd(rows, cols, sl.aoff, X, sl.uoff, U, sl.soff, S, sl.voff, VT)
            i = w.bonds[p+1].table[sl.mid.codes[sl.present]]
            D = np.minimum(np.where(i >= 0, w.bonds[p+1].dims[np.maximum(i, 0)], 0), k)
            g = np.nonzero(D > 0)[0]
            r_, c_, D_ = rows[g], cols[g], D[g]
            poff, psz = excl(D_*c_); qoff, qsz = excl(r_*D_)
            P, Q = np.zeros(max(psz, 1)), np.zeros(max(qsz, 1))
            Z1 = Z.copy()
            gemm_blocks(lib, 1, 0, D_, c_, r_, U, sl.uoff[g], k[g], Z, sl.aoff[g], c_, P, poff, c_)            # A^T Z
            gemm_blocks(lib, 0, 0, r_, c_, D_, U, sl.uoff[g], k[g], P, poff, c_, Z1, sl.aoff[g], c_, -1.0, 1.0)  # (1 - A A^T) Z
            gemm_blocks(lib, 0, 1, r_, D_, c_, Z1, sl.aoff[g], c_, VT, sl.voff[g], c_, Q, qoff, D_)          # ... B^T
            gemm_blocks(lib, 0, 0, r_, c_, D_, Q, qoff, D_, VT, sl.voff[g], c_, Z1, sl.aoff[g], c_, -1.0, 1.0) # ... (1 - B^T B)
            d1 += float(np.dot(Q[:qsz], Q[:qsz]))
            d2 += float(np.dot(Z1, Z1))
            if p == K-2:
                d1 += float(np.dot(P[:psz], P[:psz]))
            w._split(p, th, x, 0, 0.0, True, keep=D)                     # A_p = the leading D_m vectors used above
            L = grow(L, p) if p < K-2 else None
        self._var = (d1, d2)
        return d1, d2

    # ---------------------------------------------------------------- measurements
    def expect(self, mpo):
        """<psi| O |psi> / <psi|psi> for every output channel of the MPO (a full left contraction; any gauge)."""
        env = Env(EnvLayout(self.bonds[0], mpo.q[0]), None); env.data = np.zeros(env.lay.size)
        env.data[env.lay.off[env.lay.off >= 0]] = 1.0
        for p in range(self.K):
            env = self.grow_left(env, p, mpo)
        out = env.lay.off.reshape(len(mpo.outputs), -1)[:, 0]
        val = np.where(out >= 0, env.data[np.maximum(out, 0)], 0.0)
        if not hasattr(self, '_norm_mpo'):
            self._norm_mpo = self._build_mpo(norm=True)
        if mpo is self._norm_mpo:
            return val
        nrm = self.expect(self._norm_mpo)[0]
        return val / nrm

    def energy(self):
        if not hasattr(self, '_h_mpo'):
            self._h_mpo = self._build_mpo(h=1.0)
        return float(self.expect(self._h_mpo)[0])

    def s2(self):
        if not hasattr(self, '_s2_mpo'):
            self._s2_mpo = self._build_mpo(h=0.0, s2=1.0, s2_const=self.sz*(self.sz+1))
        return float(self.expect(self._s2_mpo)[0])

    def rdm1(self):
        """gamma[s][p, q] = <c+_{p s} c_{q s}> (orbital indices) for k_p = k_q, and n_f[s][k] = <F+_{k s} F_{k s}>.
        Active-space models only: a lattice model raises NotImplementedError in its build_mpo(rdm=True) (its one-body
        density matrix is edc.qcdmrg.obs.green, by contraction of the MPS)."""
        if not hasattr(self, '_rdm_mpo'):
            self._rdm_mpo = self._build_mpo(rdm=True)
        mpo = self._rdm_mpo
        val = self.expect(mpo)
        K = self.K
        gam = np.zeros((2, K, K))
        for (_, i, j, s), v in zip(mpo.outputs, val):
            a, b = self.order[i], self.order[j]
            gam[s, a, b] = v; gam[s, b, a] = v
        f, kp, Nc = self.model.f, self.model.kp, self.model.mom.n
        same = kp[:, None] == kp[None, :]
        w = np.where(same, f[:, None]*f[None, :], 0.0)
        nf = np.zeros((2, Nc))
        for s in (0, 1):
            np.add.at(nf[s], kp, np.sum(w*gam[s], axis=1))
        return gam, nf


def davidson(apply, diag, x0, tol=1e-10, maxit=400, maxsub=24, keep=4, dense_below=64, info=None, precond=True):
    """Lowest eigenpair with the Jacobi (diagonal) preconditioner; returns (E, vector, iterations, residual norm).
    info (a dict): filled with the residual norm of every iteration ('res') and the two lowest Ritz values of the last
    projected problem ('ritz').  precond=False: no preconditioner (for comparisons)."""
    n = x0.size
    if info is not None:
        info['res'] = []; info['ritz'] = None
    if n <= dense_below:
        H = np.empty((n, n))
        for i in range(n):
            e = np.zeros(n); e[i] = 1.0; H[:, i] = apply(e)
        w, v = np.linalg.eigh(0.5*(H+H.T))
        return float(w[0]), v[:, 0].copy(), 0, 0.0
    V = np.zeros((maxsub, n)); AV = np.zeros((maxsub, n))
    nx = np.linalg.norm(x0)
    x = x0/nx if nx > 0 else np.random.default_rng(0).standard_normal(n)
    x /= np.linalg.norm(x)
    V[0] = x; AV[0] = apply(x); k = 1
    theta, u = 0.0, x
    for it in range(1, maxit+1):
        Hs = V[:k] @ AV[:k].T; Hs = 0.5*(Hs+Hs.T)
        w, y = np.linalg.eigh(Hs)
        theta = float(w[0]); u = y[:, 0] @ V[:k]; Au = y[:, 0] @ AV[:k]
        r = Au - theta*u; rn = np.linalg.norm(r)
        if info is not None:
            info['res'].append(float(rn)); info['ritz'] = [float(x) for x in w[:2]]
        if rn < tol:
            return theta, u/np.linalg.norm(u), it, rn
        if k == maxsub:
            m = min(keep, k)
            V[:m] = y[:, :m].T @ V[:k]; AV[:m] = y[:, :m].T @ AV[:k]; k = m
        d = diag - theta if precond else np.ones(n)
        small = np.abs(d) < 1e-12
        d[small] = np.where(d[small] >= 0, 1e-12, -1e-12)
        t = r/d
        for _ in range(2):
            t -= V[:k].T @ (V[:k] @ t)
        nt = np.linalg.norm(t)
        if nt < 1e-12*max(1.0, np.linalg.norm(r/d)):
            t = r.copy()
            for _ in range(2):
                t -= V[:k].T @ (V[:k] @ t)
            nt = np.linalg.norm(t)
            if nt < 1e-14:
                return theta, u/np.linalg.norm(u), it, rn
        V[k] = t/nt; AV[k] = apply(V[k]); k += 1
    return theta, u/np.linalg.norm(u), maxit, rn
