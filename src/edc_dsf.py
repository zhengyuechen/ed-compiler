"""Longitudinal structure factor between translation-only sectors.

For U(t)|s> = |t s>, the character of a sector is exp(-i k.t).
Since f(t s) = exp(i q.t) f(s), S^z_q changes that character to
exp(-i (k+q).t).  A compatible orbit representative r has stabiliser
H_r; its normalised basis vector is sqrt(|G|/|H_r|) P_k|r>, and its
amplitude at t r is chi_k(t)* sqrt(|H_r|/|G|).  Thus the common
orbit's normalisation cancels and (S^z_q psi)_r = f(r) psi_r; if r
is absent in the source bitmap, the coefficient is zero.  f is
computed using the ORIGINAL site labels and includes basis offsets.
"""
import numpy as np
import ctypes
import time
from scipy.linalg import eigh_tridiagonal
import edc_sub
import edc_hubbard_sym as hs


def target_momentum(k, q):
    return tuple((float(a) + float(b)) % (2*np.pi) for a, b in zip(k, q))


def _equiv(a, b):
    return np.allclose(np.exp(1j*np.asarray(a)), np.exp(1j*np.asarray(b)), atol=1e-10, rtol=0)


class TranslationSector(edc_sub.SubEngine):
    def _source(self, m2, batch=0, stored=0, batch_fp32=False, batch_lanes=False, batch_fp16=False):
        L, w, nup, cosets, nK, nbytes, real, flip, target, rank64 = self._src_args
        return edc_sub.source(L, w, m2, nup, cosets, nK, nbytes, real, flip, target,
                              rank64, batch, self.incremental, stored, batch_fp32,
                              batch_lanes, batch_fp16, pull_flip=True)

    def __init__(self, model, nup, cl, k, device='cpu', **kwargs):
        if kwargs.get('point_ops', ['E']) != ['E'] or kwargs.get('store_states', True) is not True:
            raise ValueError('translation-only and stored representatives are required')
        kwargs['point_ops'] = ['E']; kwargs['store_states'] = True
        perms, chars, ops = cl.group(k, 'X0', allowed=['E'])
        expected = [np.exp(-1j*(k[0]*i+k[1]*j)) for j in range(cl.m) for i in range(cl.n1)]
        if ops != ['E'] or len(perms) != cl.Nc or not np.allclose(chars, expected, atol=1e-12):
            raise ValueError('unexpected translation group or characters')
        if not any(_equiv(k, p) for p in cl.momenta()):
            raise ValueError('momentum is not allowed on this torus')
        super().__init__(model, nup, cl, k, 'X0', 0, device=device, **kwargs)
        if self.devices and len(self.devices) > 1:
            raise ValueError('multi-device sectors are not supported')
        self.cluster, self.momentum, self.nup = cl, tuple(k), nup


def _compatible(src, dst):
    if src.cluster is not dst.cluster or src.nup != dst.nup or src.device != dst.device:
        raise ValueError('sectors must share cluster, particle count and device')
    if src.top != dst.top or src._order != dst._order or src._perms != dst._perms:
        raise ValueError('sectors do not share group and relabelling')
    for key in ('MINT', 'KARG', 'SPTR', 'SIDX', 'PTK', 'QIDX', 'QMIN', 'OFFQ', 'JAP', 'JB', 'LOWS', 'OFF'):
        if not np.array_equal(src.host[key], dst.host[key]):
            raise ValueError('sectors differ in shared table ' + key)


def candidate_index(eng, states):
    """Vectorised index_of from edc_sub.source; inputs must be representatives."""
    xp = eng.xp; a = eng.dev if eng.device == 'gpu' else eng.arrs
    states = xp.asarray(states, dtype=xp.uint64)
    nr = eng.cluster.N-eng.w; lb = nr//2; nh = 1 << (nr-lb)
    top = (states >> np.uint64(nr)).astype(xp.int64)
    rho = states & np.uint64((1 << nr)-1)
    p = eng.nup - hs._popcount64(top).astype(xp.int64)
    return (a['OFFQ'][a['QIDX'][top]] + a['JAP'][p*nh+(rho >> np.uint64(lb)).astype(xp.int64)]
            + a['JB'][(rho & np.uint64((1 << lb)-1)).astype(xp.int64)]).astype(xp.int64)


def _form_factor(eng, states, q, coeff=None):
    xp = eng.xp; cl = eng.cluster
    coeff = np.ones(cl.nb, complex) if coeff is None else np.asarray(coeff, complex)
    if coeff.shape != (cl.nb,):
        raise ValueError('coeff must contain one value per sublattice')
    pos = np.asarray([cl.position(i) for i in range(cl.N)], float)
    phase = coeff[np.array([cl.where(i)[0] for i in range(cl.N)])] * np.exp(1j*(pos @ np.asarray(q)))
    out = xp.zeros(len(states), dtype=xp.complex128)
    for old in range(cl.N):
        z = ((states >> np.uint64(eng._new[old])) & np.uint64(1)).astype(xp.float64)-0.5
        out += phase[old]*z
    return out


def sz_q(src, dst, q, psi, coeff=None, chunk=1 << 18):
    _compatible(src, dst)
    if not _equiv(dst.momentum, target_momentum(src.momentum, q)):
        raise ValueError('target momentum must equal k+q')
    if not any(_equiv(q, p) for p in src.cluster.momenta()):
        raise ValueError('q is not allowed on this torus')
    if chunk <= 0 or psi.shape != (src.dim,):
        raise ValueError('invalid chunk or psi shape')
    xp = src.xp; a = src.dev if src.device == 'gpu' else src.arrs
    b = dst.dev if dst.device == 'gpu' else dst.arrs
    out = xp.zeros(dst.dim, dtype=xp.complex128)
    for start in range(0, dst.dim, chunk):
        states = b['ST'][start:start+chunk]; idx = candidate_index(src, states)
        word = a['BITS'][idx >> 6]; bit = idx & 63
        present = ((word >> bit.astype(xp.uint64)) & np.uint64(1)).astype(xp.bool_)
        lower = (np.uint64(1) << bit.astype(xp.uint64)) - np.uint64(1)
        row = a['RANK'][idx >> 6].astype(xp.int64) + hs._popcount64(word & lower).astype(xp.int64)
        if src.dim:
            values = psi[xp.minimum(row, src.dim-1)] * present
            out[start:start+len(states)] = _form_factor(src, states, q, coeff)*values
    return out


def _site_coefficients(eng, q, coeff=None):
    cl = eng.cluster
    coeff = np.ones(cl.nb, complex) if coeff is None else np.asarray(coeff, complex)
    if coeff.shape != (cl.nb,):
        raise ValueError('coeff must contain one value per sublattice')
    phase = np.empty(cl.N, complex)
    for old in range(cl.N):
        phase[eng._new[old]] = coeff[cl.where(old)[0]] * np.exp(1j*np.dot(q, cl.position(old)))
    return phase


def _stabilisers(eng, states, chunk=1 << 18):
    xp = eng.xp
    out = xp.zeros(len(states), dtype=xp.float64)
    for start in range(0, len(states), chunk):
        s = states[start:start+chunk]
        count = xp.zeros(len(s), dtype=xp.float64)
        for perm in eng._perms:
            t = xp.zeros_like(s)
            for old, new in enumerate(perm):
                t |= ((s >> np.uint64(old)) & np.uint64(1)) << np.uint64(new)
            count += (t == s)
        out[start:start+len(s)] = count
    return out


def spm_q(src, dst, q, psi, sign=+1, coeff=None):
    """Apply S^sign_q in pull form, from (nup,k) to (nup+sign,k+q).

    For a target representative r', sum over created bits a and put
    t=r' xor 2**a. If t=g r for source representative r, its full-basis
    amplitude is chi_k(g)^* sqrt(|St_r|/|G|) psi_r. Multiplying by the
    target normalisation gives c_a exp(i q.r_a) chi_k(g)^*
    sqrt(|St_r|/|St_r'|) psi_r. rep_of(t) instead returns h=g^-1
    taking t to r and ph=chi_k(h)=chi_k(g)^*, the Hamiltonian pull phase.
    """
    if sign not in (-1, 1) or dst.nup != src.nup + sign:
        raise ValueError('target particle count must equal nup+sign')
    if src.cluster is not dst.cluster or src.device != dst.device or src.top != dst.top or src._order != dst._order or src._perms != dst._perms:
        raise ValueError('sectors must share cluster, device, group and relabelling')
    if not _equiv(dst.momentum, target_momentum(src.momentum, q)) or not any(_equiv(q, p) for p in src.cluster.momenta()):
        raise ValueError('q must be allowed and target momentum must be k+q')
    if psi.shape != (src.dim,):
        raise ValueError('invalid psi shape')
    xp = src.xp
    a = dst.dev if dst.device == 'gpu' else dst.arrs
    states = a['ST'][:dst.dim]
    sq = _stabilisers(dst, states)
    c = xp.asarray(_site_coefficients(src, q, coeff), dtype=xp.complex128)
    x = xp.ascontiguousarray(psi, dtype=xp.complex128)
    y = xp.zeros(dst.dim, dtype=xp.complex128)
    if dst.dim and src.dim:
        src._ensure_bound()
        if src.device == 'gpu':
            src.mod.get_function('pull_flip')(((dst.dim+src.block-1)//src.block,), (src.block,),
                    (states, sq, c, x, y, np.int64(dst.dim), np.int32(sign == 1)))
        else:
            ptr = lambda z: ctypes.c_void_p(z.ctypes.data)
            src.lib.pull_flip(ptr(states), ptr(sq), ptr(c), ptr(x), ptr(y), ctypes.c_int64(dst.dim), ctypes.c_int(sign == 1))
    return y


class _ComplexEngine:
    """Complex-linear wrapper for a real-kernel sector: H (u + i v) = H u + i H v.

    A real FP64 one-device engine with a batched product applies H to the real and imaginary parts as two interleaved
    columns of one pass: the complex128 buffers are viewed as (dim, 2) float64 arrays (no copy) and the connectivity
    (representatives, indices, phases) is computed once for both parts.  Other engines, or batched=False, use two
    scalar products on copies of the parts."""
    def __init__(self, eng, batched=None):
        self.eng, self.xp, self.dim, self.real = eng, eng.xp, eng.dim, False
        ok = (hasattr(eng, 'batched') and not getattr(eng, 'fp32', False) and not getattr(eng, 'fp16', False)
              and not getattr(eng, 'antiunitary', False) and not (getattr(eng, 'devices', None) and len(eng.devices) > 1))
        self._apply = eng.batched(2) if (ok if batched is None else (batched and ok)) else None
        if eng.xp is np and hasattr(eng, 'lib') and not getattr(eng, 'fp32', False):
            # the generated library's threaded vdot_re / axpy / scale2 run on the complex vectors as 2 n doubles (real part
            # of <a|b>, real coefficients), so Lanczos uses them instead of single-threaded complex BLAS
            self.lib = eng.lib

    def matvec(self, x, y, accumulate=False):
        xp = self.xp
        if self._apply is not None and y.dtype == xp.complex128 and y.flags.c_contiguous and y.shape == (self.dim,):
            a = xp.ascontiguousarray(x, dtype=xp.complex128)
            if a is y or xp.may_share_memory(a, y):        # the generated kernels assume input and output do not overlap
                a = a.copy()
            self._apply(a.view(xp.float64).reshape(self.dim, 2), y.view(xp.float64).reshape(self.dim, 2), accumulate=accumulate)
            return y
        for part in ('real', 'imag'):
            a = xp.ascontiguousarray(getattr(x, part)); b = xp.empty_like(a)
            self.eng.matvec(a, b)
            if accumulate: getattr(y, part)[:] += b
            else: getattr(y, part)[:] = b
        return y


def phase_real(phi, tol=1e-13):
    """(u, record): phi = exp(i theta) u with u real, up to a relative imaginary norm <= tol (u is then returned, else
    None).  theta = arg(phi^T phi) / 2 minimises the imaginary norm of exp(-i theta) phi.  For a real Hamiltonian the
    spectral function of phi equals that of u (|exp(i theta)| = 1), so the Krylov chain can run on real vectors.
    Real temporaries of half the source's size only."""
    xp = np if isinstance(phi, np.ndarray) else __import__('cupy')
    if not xp.iscomplexobj(phi):
        return phi, dict(path='real', phase=0.0, imag_rel=0.0)
    re, im = phi.real, phi.imag
    rr = float(xp.vdot(re, re).item()); ii = float(xp.vdot(im, im).item()); ri = float(xp.vdot(re, im).item())
    if rr + ii == 0:
        return None, dict(path='complex', phase=0.0, imag_rel=0.0)
    theta = 0.5*float(np.arctan2(2*ri, rr - ii))          # arg(phi^T phi), phi^T phi = rr - ii + 2 i ri
    c, s_ = float(np.cos(theta)), float(np.sin(theta))
    # |Im(exp(-i theta) phi)| = |c im - s re|, formed as a vector: the scalar form c^2 ii + s^2 rr - 2 c s ri cancels
    # catastrophically (precision only ~1e-8 relative)
    w = im*c
    if s_ != 0.0:
        w -= re*s_
    rec = dict(phase=theta, imag_rel=float(xp.linalg.norm(w).item())/float(np.sqrt(rr + ii)))
    del w
    if rec['imag_rel'] > tol:
        return None, dict(rec, path='complex')
    u = re*c                                               # Re(exp(-i theta) phi) = c re + s im
    if s_ != 0.0:
        u += im*s_
    return xp.ascontiguousarray(u), dict(rec, path='real')


def spectrum(dst, phi, E0, steps=200, fast=True):
    """Return poles, weights, norm2, two first moments, Lanczos A/B, and the source path.

    fast (real sector only): a source that is real up to a global phase runs as a real Krylov chain ('real'); a truly
    complex one applies H to its two parts in one batched pass ('complex').  fast=False: the complex wrapper with two
    scalar products for every source.  On the real path dst._lanczos records the chain of u = exp(-i theta) phi
    (theta in source['phase']); a replay of its vectors must multiply by exp(i theta) to recover phi's (cross spectra)."""
    xp = dst.xp
    if steps < 1 or phi.shape != (dst.dim,):
        raise ValueError('invalid steps or vector shape')
    norm2 = float(xp.vdot(phi, phi).real.item())
    if norm2 == 0:
        return dict(poles=np.array([]), weights=np.array([]), norm2=0., first_moment=0., direct_first_moment=0., A=np.array([]), B=np.array([]),
                    source=dict(path='zero'))
    u, src = (phase_real(phi) if (fast and dst.real) else (None, dict(path='complex')))
    if u is not None:
        eng, v = dst, xp.ascontiguousarray(u, dtype=xp.float64)
    else:
        eng = _ComplexEngine(dst, batched=fast) if dst.real else dst
        v = xp.ascontiguousarray(phi, dtype=xp.complex128)
        if dst.real:
            src['batched'] = eng._apply is not None
    hv = xp.empty_like(v); eng.matvec(v, hv)
    direct = float((xp.vdot(v, hv).real - E0*norm2).item())
    del hv
    hs.lanczos(eng, tol=-1, stable=steps+1, small=0, maxit=steps, v0=v/np.sqrt(norm2))
    if eng is not dst: dst._lanczos = eng._lanczos
    A = np.asarray(eng._lanczos['A'], float); B = np.asarray(eng._lanczos['B'], float)
    if len(A) == 1: theta, U = A.copy(), np.ones((1, 1))
    else: theta, U = eigh_tridiagonal(A, B[:-1])
    poles = theta-E0; weights = norm2*abs(U[0])**2
    return dict(poles=poles, weights=weights, norm2=norm2, first_moment=float(poles @ weights),
                direct_first_moment=direct, A=A, B=B, source=src)


def broaden(poles, weights, omega, eta, kind='lorentz'):
    if eta <= 0 or kind not in ('lorentz', 'gauss'):
        raise ValueError('eta must be positive; kind must be lorentz or gauss')
    d = np.asarray(omega)[..., None]-np.asarray(poles)
    kernel = eta/(np.pi*(d*d+eta*eta)) if kind == 'lorentz' else np.exp(-0.5*(d/eta)**2)/(np.sqrt(2*np.pi)*eta)
    return kernel @ np.asarray(weights)


def path_spectrum(model, cl, k0, qpath, probe='z', steps=200, device='gpu', *,
                  nup, solver_tol, maxiter, seed, ground_file=None, omega=None,
                  eta=None, kind='lorentz', coeff=None, sector_kwargs=None):
    """Compute a path from one ground state; solver settings are explicit.

    A ground_file is reused only if the generated source, couplings and
    representative list match; its residual is checked against solver_tol.
    GPU memory reports the largest sampled device allocation (not a profiler peak).
    """
    import hashlib
    import os
    change = 0 if probe == 'z' else (1 if probe == '+' else -1)
    if (probe not in ('z', '+', '-') or solver_tol <= 0 or maxiter < 1 or steps < 1
            or not 0 <= nup <= cl.N or not 0 <= nup+change <= cl.N):
        raise ValueError('invalid probe or solver settings')
    if (omega is None) != (eta is None):
        raise ValueError('omega and eta must be supplied together')
    qs = [tuple(q) for q in qpath]
    if not any(_equiv(k0, p) for p in cl.momenta()) or any(not any(_equiv(q, p) for p in cl.momenta()) for q in qs):
        raise ValueError('k0 and every q must be allowed momenta')
    opts = dict(sector_kwargs or {})
    if 'top' in opts:
        raise ValueError('top is selected by the source sector')
    def sync():
        if device == 'gpu':
            src.xp.cuda.get_current_stream().synchronize()
    t = time.perf_counter()
    src = TranslationSector(model, nup, cl, k0, device=device, **opts)
    sync(); setup = time.perf_counter()-t
    xp = src.xp
    states = src.dev['ST'][:src.dim].get() if device == 'gpu' else src.arrs['ST'][:src.dim]
    identity = hashlib.sha256(src.src.encode())
    for name in sorted(src.host):
        identity.update(name.encode()); identity.update(np.asarray(src.host[name]).tobytes())
    identity.update(states.tobytes())
    digest = identity.hexdigest()
    t = time.perf_counter()
    if ground_file is not None and os.path.exists(ground_file):
        with np.load(ground_file, allow_pickle=False) as data:
            if str(data['digest']) != digest:
                raise ValueError('ground-state file does not match source sector and Hamiltonian')
            psi = xp.asarray(data['psi'])
        if psi.shape != (src.dim,) or abs(float(xp.vdot(psi, psi).real.item())-1) > 1e-10:
            raise ValueError('invalid saved ground-state vector')
        hpsi = xp.empty_like(psi); src.matvec(psi, hpsi)
        E0 = float(xp.vdot(psi, hpsi).real.item())
        residual = float(xp.linalg.norm(hpsi-E0*psi).item())
    else:
        hs.lanczos(src, tol=solver_tol, rtol=solver_tol, maxit=maxiter, seed=seed)
        psi, E0, residual = hs.ground_state_vector(src)
    if residual > solver_tol * max(1., abs(E0)):
        raise RuntimeError(f'ground-state residual {residual} exceeds requested relative target')
    if ground_file is not None and not os.path.exists(ground_file):
        with open(ground_file, 'xb') as stream:
            np.savez(stream, psi=psi.get() if device == 'gpu' else psi, digest=digest)
    sync(); ground_seconds = time.perf_counter()-t
    targets = [target_momentum(k0, q) for q in qs]
    keys = [tuple(np.round(np.exp(1j*np.asarray(k)), 12)) for k in targets]
    last = {key: i for i, key in enumerate(keys)}
    cache, results = {}, []
    peak = 0
    for i, (q, k, key) in enumerate(zip(qs, targets, keys)):
        t = time.perf_counter()
        if key not in cache:
            cache[key] = TranslationSector(model, nup+change, cl, k, device=device, top=src.top, **opts)
        dst = cache[key]
        sync(); sector_seconds = time.perf_counter()-t
        t = time.perf_counter()
        phi = sz_q(src, dst, q, psi, coeff=coeff) if probe == 'z' else spm_q(src, dst, q, psi, 1 if probe == '+' else -1, coeff=coeff)
        sync(); probe_seconds = time.perf_counter()-t
        t = time.perf_counter(); spec = spectrum(dst, phi, E0, steps=steps)
        sync(); spectrum_seconds = time.perf_counter()-t
        norm = spec['norm2']
        spec.update(q=q, momentum=k, target_dim=dst.dim,
                    sum_rule_error=abs(sum(spec['weights'])-norm)/norm if norm else 0.,
                    seconds=dict(sector=sector_seconds, probe=probe_seconds, spectrum=spectrum_seconds))
        if omega is not None:
            spec['broadened'] = broaden(spec['poles'], spec['weights'], omega, eta, kind)
        if device == 'gpu':
            free, total = xp.cuda.runtime.memGetInfo()
            peak = max(peak, total-free)
            spec['device_bytes_sampled'] = total-free
        else:
            spec['device_bytes_sampled'] = None
        results.append(spec)
        if last[key] == i:
            del cache[key]
        del dst, phi
    return dict(E0=E0, residual=residual, source_dim=src.dim, results=results,
                seconds=dict(source_setup=setup, ground=ground_seconds),
                device_peak_bytes_sampled=peak if device == 'gpu' else None)
