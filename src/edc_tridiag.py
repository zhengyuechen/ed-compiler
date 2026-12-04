"""Full spectrum of a symmetric tridiagonal (Lanczos) matrix.

scipy's default driver for the full spectrum, LAPACK stemr, can stop with info > 0 ("did not converge") on Lanczos
matrices that ran past convergence: tiny off-diagonal entries and clusters of nearly equal Ritz values.  Whether it
does depends on the BLAS/LAPACK build and the CPU (seen on a CI runner with Python 3.9, not on others).  stev (implicit
QL/QR) gives the same spectrum on those matrices; it is used only when stemr fails, so results elsewhere are unchanged.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal, LinAlgError


def eigh_full(d, e):
    """Eigenvalues (ascending) and eigenvectors (columns) of the tridiagonal matrix with diagonal d, off-diagonal e."""
    d = np.asarray(d, dtype=float); e = np.asarray(e, dtype=float)
    if len(d) == 1:
        return d.copy(), np.ones((1, 1))
    try:
        return eigh_tridiagonal(d, e)
    except LinAlgError:
        return eigh_tridiagonal(d, e, lapack_driver='stev')
