"""The example of part 2 in README.md: found-failed rows, one exact failure, no covariate, the likelihood falls from the flat law, and yet a maximum."""
from test_ranges import *
def data(): 
    r = [(1.5, 80., 1.5)]*20+[(33., inf, 12.)]*100+[(11., 30., 11.)]+[(61., 61., 1.5)]; s, e, l = np.log(np.array(r)).T; e = np.where(np.array(r)[:, 1] == inf, inf, e); return Rows(s, e, l, np.ones((len(r), 1)))
if __name__ == "__main__":
    D = data(); rng = np.random.default_rng(0)
    for link in ("cloglog", "probit"):
        B = rg.bound(D, link); every = tl.charts(D, link, 1)[2]; L, (b, c) = tl.climb(D, link, every, [np.r_[rng.uniform(-3, 2.5), rng.normal(0, 3)] for _ in range(20)])
        print(link, "B between", B[0], B[1], "slope", rg.slope(D, link, B[2]), rg.verdict(D, link)[0], "best", L, "at b", b, "c", c)
