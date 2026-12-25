"""python check_against_certify.py SEED COUNT RUNNING: groups() without a covariate against ../highest_peak/certify_laws.py, which covers the plane another way and was written by another session"""
import sys, os, time, collections
import numpy as np
sys.path.insert(0, os.environ.get("PEAK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "highest_peak")))
import certify_laws, weibull_windows as ww
from test_weibull_windows import sample, arrays, mix
if __name__ == "__main__":
    seed, count, run = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(seed); T = collections.Counter(); bad = []
    for i in range(count):
        un = sample(rng, 0, run); d, y, l, r, x = np.array([(u[0], u[1], 0 if u[2] is None else u[2], np.inf if u[3] is None else u[3], 0) for u in un], float).T
        try: mine = ww.groups(un, True)[0] if not mix(arrays(un)) else "none (a mix)"
        except ww.Open as e: mine = "open: "+str(e)
        his = certify_laws.certify("Weibull", y, 1-d, np.ones(len(y)), l, r)[0].split(":")[0]; T[mine, his] += 1
        if (mine == "maximum" and his in ("none", "no limit")) or (mine.startswith("none") and his == "highest"): bad.append((mine, his, un))
    print("seed", seed, count, "samples,", run, "running:", dict(T)); print("   against each other", len(bad), bad[:1])
