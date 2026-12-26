import subprocess, pathlib, os, re
R = pathlib.Path("CHECKOUT_TO_BREAK")
N = R / "surpyval/univariate/nonparametric"
W, P, X, T = N/"_window_ceiling.py", N/"_npmle_proof.py", N/"_existence.py", N/"turnbull.py"
M = [
 ("a _alone without the slope", W, "max(float(slope.max()) - units, 0)", "0.0"),
 ("b _falls always", W, "return least < start - 1e-9 * (1.0 + abs(start))", "return True"),
 ("c _falls never", W, "return least < start - 1e-9 * (1.0 + abs(start))", "return False"),
 ("d steps of the climb not counted", W, "            self.work += each\n", ""),
 ("e empty never said", W, 'stopped = "empty"', 'stopped = "limit"'),
 ("f limit of each block", P, "left = max(MOST_WORK - sum(work), 0.0)", "left = MOST_WORK"),
 ("g short of any block", P, "all(short)", "any(short)"),
 ("h climb not cut short", W, "min(steps, int(0.25 * self.most_work / each))", "steps"),
 ("i boxes left over forgotten", W, "top = max([done, floor, *left])", "top = max([done, floor])"),
]
env = dict(os.environ, PYTHONPATH=str(R), OMP_NUM_THREADS="1")
for name, f, a, b in M:
    src = f.read_text()
    if src.count(a) != 1: print(name, "NOT APPLIED", src.count(a), flush=True); continue
    f.write_text(src.replace(a, b))
    try:
        o = subprocess.run(["python","-m","pytest","-q","-x","-p","no:cacheprovider","surpyval/tests/univariate/nonparametric/test_window_ceiling.py"],cwd=R,env=env,capture_output=True,text=True,timeout=900).stdout
        print(name, "->", re.findall(r"^FAILED (?:.*::)(.*)", o, re.M)[:1] or o.strip().splitlines()[-1], flush=True)
    except subprocess.TimeoutExpired: print(name, "TIMEOUT", flush=True)
    finally: f.write_text(src)
