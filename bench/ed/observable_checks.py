"""Accuracy diagnostics for excited states, independent FTLM replicas and unbroadened DSF moments."""
import numpy as np


def excited(action, energies, vectors, scale=1.0):
    """Columns of vectors share a basis. Test physical sector membership separately."""
    V, E = np.asarray(vectors), np.asarray(energies)
    if V.ndim != 2 or E.shape != (V.shape[1],) or not E.size or scale <= 0:
        raise ValueError('check columns, energy labels and units')
    norms = np.linalg.norm(V, axis=0)
    if np.any(norms == 0):
        raise ValueError('zero eigenvector')
    V = V / norms
    r = np.linalg.norm(action(V) - V*E, axis=0)/scale
    gram_error = np.max(np.abs(V.conj().T @ V - np.eye(E.size)))
    if not np.isfinite(r).all() or not np.isfinite(gram_error):
        raise ValueError('nonfinite eigensystem')
    return dict(residuals=r.tolist(), gram_error=float(gram_error))


def thermal(samples, reference, seeds):
    """Rows are independent whole-trace estimates, not chains of the same estimate."""
    x, ref = np.asarray(samples, float), np.asarray(reference, float)
    if x.ndim != 2 or x.shape[1:] != ref.shape or len(seeds) != len(x) or len(x) < 2 or len(set(seeds)) != len(x):
        raise ValueError('need distinct replicas on the same grid')
    d = x-ref
    if not np.isfinite(d).all():
        raise ValueError('nonfinite thermal error')
    return dict(mean_error=d.mean(0).tolist(), se_mean=(d.std(0, ddof=1)/np.sqrt(len(x))).tolist(),
                rmse=np.sqrt((d*d).mean(0)).tolist())


def spectral(spec, reference):
    """Use unbroadened weights for moments and identical grids and kernels for line shape."""
    w, p = np.asarray(spec['weights']), np.asarray(spec['poles'])
    a, b = np.asarray(spec['broadened']), np.asarray(reference)
    if w.ndim != 1 or p.shape != w.shape or np.any(w < 0) or a.shape != b.shape or a.ndim != 1:
        raise ValueError('invalid DSF data')
    out = dict(weight_error=abs(float(w.sum()) - spec['norm2']),
               first_error=abs(float(p @ w) - spec['direct_first_moment']),
               max_spectral_error=float(np.max(np.abs(a-b))))
    if not np.isfinite(list(out.values())).all():
        raise ValueError('nonfinite DSF error')
    return out
