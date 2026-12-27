"""Break the new code one line at a time, in a checkout, and see whether its
tests notice. `python break_ageing.py CHECKOUT`"""
import subprocess, sys, os, time
root = sys.argv[1]; U = "surpyval/univariate/"
TESTS = ["surpyval/tests/univariate/test_profile_proof.py", "surpyval/tests/univariate/test_late_entry_proof.py"]
BREAKS = [
    ("chord and tangent swapped", U + "_profile_proof.py", "least = np.fmin(pull * tangent, pull * chord)", "least = np.fmax(pull * tangent, pull * chord)"),
    ("theta not kept at a tie", U + "_service_proof.py", "lambda p: (float(np.exp(p * ratio)), p),", "lambda p: (float(np.interp(p, powers, np.exp(powers * ratio))), p),"),
    ("no room for the tie's distance", U + "_service_proof.py", "slack = (_CLEAR + 4.0 * moved) * at", "slack = -1e-3 * at"),
    ("the second clock alone never looked at", U + "_equivalence_proof.py", "    total = float(nB @ B[:, 1] - alone[1])\n", "    return -np.inf\n    total = float(nB @ B[:, 1] - alone[1])\n"),
    ("a value for a ceiling at the late end", U + "_late_entry_proof.py", "top = min(top, float(value[k]) + float(rise))", "top = min(top, float(value[k]) - 1.0)"),
    ("late ages by the wrong side", U + "_late_entry_proof.py", "over = late + sign * half * late_slope", "over = late - sign * half * late_slope"),
    ("no refusal as k runs off", U + "_equivalence_proof.py", "    return bool(found.top < value)\n", "    return False\n"),
    ("p that no effect beats", U + "service_ageing.py", "    if none is None or found is None or found.value > none[0]:\n", "    if True:\n"),
    ("every k the same", U + "_equivalence_proof.py", '    if canonical_name(dist) != "Exponential" or d.names:\n        return\n    end, start', '    return\n    end, start'),
    ("drawn together", U + "_service_proof.py", "        end = _drawn_together(d)\n", "        end = None\n"),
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
