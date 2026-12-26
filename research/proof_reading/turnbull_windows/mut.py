import subprocess, pathlib, os, re
R = pathlib.Path("CHECKOUT_TO_BREAK")
N = R / "surpyval/univariate/nonparametric"
W, P, X, T = N/"_window_ceiling.py", N/"_npmle_proof.py", N/"_existence.py", N/"turnbull.py"
M = [
 ("1 ceiling: rows of a window that can be empty add nothing", W, "float(self.N @ a) + float(self.alone[go].sum())", "float(self.N @ a) - 1.0 * go.sum()"),
 ("2 chord replaced by the tangent at the middle", W, "a = np.where(go, 0.0, -np.log(low) - b * low)", "a = np.where(go, 0.0, -np.log(0.5 * (low + u)) - b * 0.5 * (low + u))"),
 ("3 least masses 30% too great", W, "np.array(out) * (1.0 - 1e-9) - 1e-15", "np.array(out) * 1.3"),
 ("4 second order: the convex part at the box's upper side", W, "(self.N / l**2)", "(self.N / u**2)"),
 ("5 boxes left over forgotten", W, "top = max([done, floor, *left])", "top = max([done, floor])"),
 ("6 existence said with boxes at 0 open", W, "exists = all(-box[0] <= floor or not np.any(box[2] <= 0) for box in boxes)", "exists = True"),
 ("7 box at 0 done within half the limit", W, "(floor if zero else floor + _LEFT)", "(floor + _LEFT)"),
 ("8 rows left out not asked for", P, "sure and carries_over(whole, less, among)", "sure"),
 ("9 several blocks: existence from one", P, " and len(blocks(less).start) == 1\n    return Search", "\n    return Search"),
 ("10 rows that failed late: curve one piece late", X, "np.cumsum(found.better)[: len(model.x)]", "np.cumsum(found.better)[1 : len(model.x) + 1]"),
 ("11 pieces without mass: slope taken as 0 in the second order", W, "off = (p <= 0) & (D < 0)", "off = (p <= 0)"),
 ("12 mass after the ladder dropped", T, "p[len(x)] = max(float(after[-1]), 0.0)", "p[len(x)] = 0.0"),
 ("13 weights not of mean 1 in the check", T, "n = n * (w * (n.sum() / np.sum(n * w)))", "n = n * w"),
 ("14 second order: _most half as high", W, "high += (self.K + m + 64.0) * _EPS * size\n            before", "high *= 0.5\n            before"),
]
env = dict(os.environ, PYTHONPATH=str(R), OMP_NUM_THREADS="1")
M.append(("1b window that can be empty: 1.5 x its best",W,"float(self.alone[go].sum())","1.5 * float(self.alone[go].sum())"))
M.append(("15 second set of s: bound without the slopes",W,"float(v @ ends) + g.max()","float(v @ ends) + np.median(g)"))
M.append(("16 _alone after few steps: slope left out",W,"max(float(slope.max()) - units, 0)","0.0"))
M.append(("17 left out: work never counted",W,"self.work += int(A.nnz) + 2000","pass"))
M.append(("18 short said always",P,"bool(np.array_equal(near, q))","True"))
for name, f, a, b in M:
    src = f.read_text()
    if src.count(a) != 1: print(name, "NOT APPLIED", src.count(a), flush=True); continue
    f.write_text(src.replace(a, b))
    try:
        o = subprocess.run(["python","-m","pytest","-q","-x","-p","no:cacheprovider","surpyval/tests/univariate/nonparametric/test_window_ceiling.py"],cwd=R,env=env,capture_output=True,text=True,timeout=900).stdout
        print(name, "->", re.findall(r"^FAILED (?:.*::)(.*)", o, re.M)[:1] or o.strip().splitlines()[-1], flush=True)
    except subprocess.TimeoutExpired: print(name, "TIMEOUT", flush=True)
    finally: f.write_text(src)
