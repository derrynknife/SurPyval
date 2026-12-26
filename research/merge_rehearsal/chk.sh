P=/tmp/claude-0/s/829236739211/scratchpad/v12/bin/python; export OMP_NUM_THREADS=1 PYTHONPATH=$PWD
git diff --name-only --diff-filter=U
grep -rnE "^(<<<<<<<|>>>>>>>) " --include=* surpyval docs scripts tests .github DECISIONS.md 2>/dev/null | head
$P -m flake8 surpyval scripts conftest.py | head -20
$P -m black --check -q surpyval scripts conftest.py || $P -m black --check surpyval scripts conftest.py 2>&1 | head
$P -m isort --check-only surpyval scripts conftest.py | head -5
$P - <<'Q'
import pkgutil,importlib,warnings,sys
warnings.simplefilter("ignore"); import surpyval
bad=0
for m in pkgutil.walk_packages(surpyval.__path__,"surpyval."):
    if ".tests" in m.name or m.name in("surpyval.pymc","surpyval.torch"): continue
    try: importlib.import_module(m.name)
    except Exception as e: print("IMPORT",m.name,repr(e)[:200])
Q
$P scripts/proof_record.py --check | tail -3
