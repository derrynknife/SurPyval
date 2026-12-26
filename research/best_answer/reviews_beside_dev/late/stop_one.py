import warnings
import numpy as np
import surpyval as sp

r = np.random.default_rng(0)
g = np.repeat(np.arange(2), 16000)
x = 10 + r.exponential(10, g.size)
m = sp.ExponentialFrailty.fit(x, groups=g, tl=10.0)
plain = sp.Exponential.fit(x, tl=10.0)      # no frailty: theta = 0
print(m.params, -m.neg_ll(), m.maximum)
print(plain.params, -plain.neg_ll(), plain.maximum)
print("units:", sp.ExponentialFrailty.fit(x, groups=g, tl=10.0, entry_selects="units").params)
n0 = sp.ExponentialFrailty.fit(x - 10, groups=g); print("no tl:", n0.params, -n0.neg_ll(), n0.maximum)
