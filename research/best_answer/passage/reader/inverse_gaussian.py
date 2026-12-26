import numpy as np
from scipy.special import log_ndtr


def logs(p, m, t):
    q = np.sqrt(t)
    x = m * q - p / q
    y = -m * q - p / q
    lf = np.logaddexp(log_ndtr(x), 2 * p * m + log_ndtr(y))
    a = log_ndtr(-x)
    ls = a + np.log(
        -np.expm1(np.minimum(2 * p * m + log_ndtr(y) - a, -1e-300))
    )
    return lf, ls
