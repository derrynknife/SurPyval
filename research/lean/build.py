"""Check files of docs/proofs/lean, and those that they import, with Lean.

    LEAN_WORK=WORK python3 research/lean/build.py [NAME ...]

``WORK`` is the folder of ``setup.sh``. Without a name all files are checked,
but for the two that take minutes. What is checked is kept in ``WORK/out`` by
the text of a file and of all that it imports, so only what changed is checked
again. A file fails if Lean gives an error, or if a theorem of it rests on
anything but the three axioms of Mathlib. It also tells of a theorem in a file
that was asked for whose name another file has too.
"""

import concurrent.futures as cf
import glob
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "docs" / "proofs" / "lean"
FILES = HERE / "SurpyvalProofs"
SLOW = {"BestOf200", "CountOf200"}
KNOWN = {"propext", "Classical.choice", "Quot.sound"}
PARTS = (
    "batteries aesop Qq proofwidgets plausible LeanSearchClient "
    "importGraph cli"
)


def text(name):
    return (FILES / f"{name}.lean").read_text(encoding="utf-8")


def imports(name):
    return re.findall(r"^import SurpyvalProofs\.(\w+)", text(name), re.M)


def key(name, known={}):
    if name not in known:
        inner = "".join(key(other) for other in sorted(imports(name)))
        known[name] = hashlib.sha256((text(name) + inner).encode()).hexdigest()
    return known[name]


def places(work):
    found = [os.path.realpath(work / "mathlib") + "/.lake/build/lib/lean"]
    for part in PARTS.split():
        found += glob.glob(f"/nix/store/*-lean4-{part}-*/.lake/build/lib/lean")
    return found


def check(name, work, path):
    out = work / "out" / "SurpyvalProofs"
    stamp = out / f"{name}.key"
    if stamp.exists() and stamp.read_text() == key(name):
        return name, True, "as before", 0.0
    start = time.time()
    done = subprocess.run(
        [str(work / "lean" / "bin" / "lean"), "-o", str(out / f"{name}.olean"),
         str(FILES / f"{name}.lean")],
        capture_output=True, text=True, env={**os.environ, "LEAN_PATH": path},
    )  # fmt: skip
    said = done.stdout + done.stderr
    axioms = set(re.findall(r"[\w.]+", " ".join(
        re.findall(r"depends on axioms: \[(.*?)\]", said, re.S))))  # fmt: skip
    good = done.returncode == 0 and axioms <= KNOWN and "sorry" not in said
    if good:
        stamp.write_text(key(name))
    problems = "" if good else said[:3000]
    return name, good, problems, time.time() - start


def theorems(name):
    return set(re.findall(r"^theorem ([^\s:({\[]+)", text(name), re.M))


def tell_same(names):
    everywhere = {}
    for file in FILES.glob("*.lean"):
        for theorem in theorems(file.stem):
            last = theorem.rsplit(".", 1)[-1]
            everywhere.setdefault(last, set()).add(file.stem)
    for name in sorted(names):
        for theorem in sorted(theorems(name)):
            others = everywhere[theorem.rsplit(".", 1)[-1]] - {name}
            if others:
                print(f"{name}: {theorem} is also in {sorted(others)}")


def main(names):
    work = Path(os.environ["LEAN_WORK"]).resolve()
    (work / "out" / "SurpyvalProofs").mkdir(parents=True, exist_ok=True)
    path = ":".join([*places(work), str(work / "out")])
    if not names:
        names = [f.stem for f in FILES.glob("*.lean") if f.stem not in SLOW]
    tell_same(names)
    todo = set()

    def add(name):
        if name not in todo:
            todo.add(name)
            for other in imports(name):
                add(other)

    for name in names:
        add(name)
    good, bad, running = set(), set(), {}
    with cf.ThreadPoolExecutor(int(os.environ.get("LEAN_JOBS", "3"))) as pool:
        while len(good) + len(bad) < len(todo):
            for name in sorted(todo - good - bad - set(running)):
                needs = set(imports(name))
                if needs & bad:
                    bad.add(name)
                    print(f"{name}: not tried, as a file it imports fails")
                elif needs <= good:
                    running[name] = pool.submit(check, name, work, path)
            if running:
                next(cf.as_completed(running.values()))
            for name in [n for n in running if running[n].done()]:
                _, fine, said, took = running.pop(name).result()
                (good if fine else bad).add(name)
                if took or not fine:
                    print(f"{name}: {'ok' if fine else 'FAILS'} {took:.0f}s")
                if said and not fine:
                    print(said, flush=True)
    print(f"{len(good)} good, {len(bad)} bad")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
