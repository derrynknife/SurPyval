import numpy as np, mpmath as mp, sys
from scipy import special

mp.mp.dps = 40
rng = np.random.default_rng(int(sys.argv[1]))
worst = []
eps = np.finfo(float).eps
import time

t0 = time.time()
while time.time() - t0 < 45:
    r = float(np.exp(rng.uniform(-7, 12)))
    a = float(int(np.exp(rng.uniform(0, 7.5))))
    m = a * float(np.exp(-abs(rng.normal(0, 1.2))))
    th = 1 / r
    q = m * th / (1 + m * th)
    S = float(special.betainc(a, r, q))
    R = 1 / mp.mpf(th)
    Q = mp.mpf(m) * mp.mpf(th) / (1 + mp.mpf(m) * mp.mpf(th))
    try:
        s = mp.betainc(a, R, 0, Q, regularized=True)
    except Exception:
        continue
    if s < 1e-280:
        continue
    T = (
        abs(float(mp.loggamma(R + a) - mp.loggamma(R) - mp.loggamma(a + 1)))
        + (a + r) * np.log1p(m * th)
        + a * abs(np.log(m))
    )
    e = float(abs(S / s - 1))
    worst.append((e / eps / (1 + T), e, r, a, m, float(s)))
worst.sort(reverse=True)
print(len(worst))
[print(*("%.3g" % v for v in w)) for w in worst[:6]]
