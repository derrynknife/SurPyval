"""What was wrong in parts 2 and 4 before the second reader's corrections. Each line must hold."""
import numpy as np, ranges as rg, seen as sn
from ranges import Rows, inf
one = lambda n: np.ones((n, 1)); rows = lambda r, exact=False: Rows(*np.array([x[:3] for x in r for _ in range(x[3])], float).T, one(sum(x[3] for x in r)), exact)
if __name__ == "__main__":
    D = rows([(0, inf, -1, 1), (-1.25, 0, -1.25, 1), (1.5, 1.625, 1.5, 1)]); v = sn.verdict(D, "probit"); print("a stretch that starts after the gathering age:", v); assert v[0] != "maximum"
    base = np.array([(1, 1, 0), (2.2, 2.2, .3), (2.5, inf, 0), (1.2, 2.8, .9), (3, inf, 1)])
    for a, o in ((1, 0), (1e-6, 0), (1e-6, 21.25), (1e6, -3e6)):
        x = base*a+o; v = [rg.verdict(rg.of_ages(x[:, 0], x[:, 1], x[:, 2], one(5), False), k)[0] for k in ("cloglog", "probit")]; print("ages times", a, "plus", o, v); assert v == ["maximum"]*2
    for name, r, want in (("2 failed in (1, 2], 3 running from 1 to 2", [(1, 2, 1, 2), (2, inf, 1, 3)], "many"), ("one inspection", [(-inf, 5, -inf, 2), (5, inf, -inf, 3)], "many"),
                          ("K = 0 throughout, two stretches", [(0, 3, 0, 7), (3, inf, 0, 1), (1.2, 2.2, 1.2, 1), (2.2, inf, 1.2, 1)], "compare")):
        v = [sn.verdict(rows(r), k)[0] for k in ("cloglog", "probit")]; print(name+":", v); assert v == [want]*2
