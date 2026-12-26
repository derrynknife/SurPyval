import mpmath as mp, numpy as np

mp.mp.dps = 40
rng = np.random.default_rng(13)
n = 25
g = 5 + 0.5 * np.log(rng.exponential(size=n))
u = np.array([11.5, 12, 12.5])
e = 5 + 0.5 * u
xs = e + 0.5 * np.exp(-u) * np.array([0.4, 2.5, 1.2])
x = np.r_[g, xs]
w = np.r_[rng.uniform(0.5, 2, n), 1.0, 1.5, 0.7]
E = [None] * n + list(e)


def l(i, m, s):
    X = mp.mpf(float(x[i]))
    z = (X - m) / s
    return (
        z
        - mp.log(s)
        - mp.exp(z)
        + (mp.exp((mp.mpf(float(E[i])) - m) / s) if E[i] is not None else 0)
    )


W = [mp.mpf(float(v)) for v in w]
f = lambda m, s: mp.fsum(W[i] * l(i, m, s) for i in range(n + 3))
G = lambda m, s: [mp.diff(f, (m, s), (1, 0)), mp.diff(f, (m, s), (0, 1))]
r = mp.findroot(lambda m, s: G(m, s), (4.957, 0.516))
m, s = r
H = mp.matrix(2, 2)
H[0, 0] = mp.diff(f, (m, s), (2, 0))
H[1, 1] = mp.diff(f, (m, s), (0, 2))
H[0, 1] = H[1, 0] = mp.diff(f, (m, s), (1, 1))
J = mp.matrix(2, 2)
for i in range(n + 3):
    q = lambda a, b: l(i, a, b)
    v = [W[i] * mp.diff(q, (m, s), (1, 0)), W[i] * mp.diff(q, (m, s), (0, 1))]
    for a in (0, 1):
        for b in (0, 1):
            J[a, b] += v[a] * v[b]
V = H**-1 * J * H**-1
print(
    "by hand",
    float(m),
    float(s),
    "robust se",
    float(mp.sqrt(V[0, 0])),
    float(mp.sqrt(V[1, 1])),
)
for k in (1, (n + 3) / (n + 2)):
    q = 1.959964 * float(mp.sqrt(V[1, 1] * k))
    print(
        "sigma",
        float(s) * np.exp(-q / float(s)),
        float(s) * np.exp(q / float(s)),
    )
