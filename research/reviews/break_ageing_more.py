"""Break the new code one line at a time, in a checkout, and see whether its
tests notice. `python break_ageing.py CHECKOUT`"""
import subprocess, sys, os, time
root = sys.argv[1]; U = "surpyval/univariate/"
import glob
TESTS = [os.path.relpath(f, root) for g in ("test_equivalence*.py", "test_service*.py", "test_profile_proof.py") for f in glob.glob(root + "/surpyval/tests/univariate/" + g)]
BREAKS = [
    ("the second clock alone never looked at", U + "_equivalence_proof.py", "    total = float(nB @ B[:, 1] - alone[1])\n", "    return -np.inf\n    total = float(nB @ B[:, 1] - alone[1])\n"),
    ("every k the same", U + "_equivalence_proof.py", '    if canonical_name(dist) != "Exponential" or d.names or not is_own(dist):\n        return\n    end, start', '    return\n    end, start'),
    ("a better one is not taken", U + "equivalence.py", "        if proof.better is not None and again:\n", "        if False:\n"),
    ("b to infinity always settled", U + "_service_proof.py", "return np.array([here]) if R * A / (b * S) + D <= 0 else none", "return np.array([here])"),
]
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=root)
def run(): 
    t = time.time(); out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "3", *TESTS], cwd=root, env=env, capture_output=True, text=True).stdout
    return [l.split("::")[-1].split(" - ")[0] for l in out.splitlines() if l.startswith("FAILED")], out.strip().splitlines()[-1], round(time.time() - t)
print("as it is", run(), flush=True)
for name, file, old, new in BREAKS:
    path = os.path.join(root, file); text = open(path).read()
    if text.count(old) != 1: print("NOT APPLIED", name, text.count(old), flush=True); continue
    try: open(path, "w").write(text.replace(old, new)); print(name, "->", run(), flush=True)
    finally: open(path, "w").write(text)
