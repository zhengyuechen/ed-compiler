"""Physical-basis validation, independent of the solver's symmetry labels."""
import numpy as np


def subspace_error(left, right):
    """Sine of the largest principal angle. Reject missing or linearly dependent columns."""
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 2 or a.shape != b.shape or not 0 < a.shape[1] <= a.shape[0]:
        raise ValueError('require equal, nonzero subspace dimensions')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite subspace')
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < a.shape[1]:
        raise ValueError('rank-deficient subspace')
    u, v = np.linalg.qr(a)[0], np.linalg.qr(b)[0]
    return float(np.linalg.norm(v - u @ (u.conj().T @ v), 2))


def diagnostics(v, energy, action, scale, reference, spin2, spin, translations, projector,
                target=1e-8, energy_atol=1e-9):
    """A reference is an independent lowest energy for the search domain, or None."""
    v = np.asarray(v)
    n = float(np.linalg.norm(v))
    if (v.ndim != 1 or not n > 0 or not np.isfinite([energy, n, scale, spin, energy_atol]).all()
            or not scale or spin < 0 or energy_atol < 0 or target not in (1e-6, 1e-8, 1e-10)):
        raise ValueError('invalid physical state, scale or tolerances')
    v = v / n

    def error(fn, lam):
        y = np.asarray(fn(v))
        if y.shape != v.shape or not np.isfinite(y).all() or not np.isfinite(lam):
            raise ValueError('invalid action')
        return float(np.linalg.norm(y - lam * v))

    r = error(action, energy) / abs(scale)
    symmetry = dict(spin2=error(spin2, spin * (spin + 1)), irrep=error(projector, 1))
    if not translations:
        raise ValueError('missing translation tests')
    for name, (op, phase) in translations.items():
        if name in symmetry or abs(abs(phase) - 1) > 1e-12:
            raise ValueError('invalid translation')
        symmetry[name] = error(op, phase)
    eig = r <= target
    sector = max(symmetry.values()) <= target
    delta = None if reference is None else float(abs(reference - energy) / abs(scale))
    if delta is not None and not np.isfinite(delta):
        raise ValueError('nonfinite reference')
    return dict(norm=n, residual=r, eigenpair_ok=eig, symmetry=symmetry, sector_ok=sector,
                energy_error=delta, ground_match=None if delta is None else eig and sector and delta <= energy_atol)
