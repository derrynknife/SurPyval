import subprocess, sys, json, os, re

W, key, lo, hi = (
    sys.argv[1],
    json.loads(sys.argv[2]),
    float(sys.argv[3]),
    float(sys.argv[4]),
)
S = ".."
cut = (lo * hi) ** 0.5


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=W, capture_output=True, text=True
    ).stdout


C = git(
    "log",
    "--first-parent",
    "--reverse",
    "--format=%h",
    "9df4b9f57..claude/proof-rehearsal-3",
).split()


def slow(c):
    git("checkout", "-qf", "--detach", c)
    r = subprocess.run(
        [
            S + "/v13/bin/python",
            S + "/w/pick.py",
            json.dumps([key]),
            str(int(hi * 1.5) + 5),
        ],
        cwd=W,
        env={
            **os.environ,
            "PYTHONPATH": W,
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
    )
    line = (r.stdout.strip().split("\n") or [""])[-1]
    m = re.search(r" ([\d.]+) s ", line)
    t = float(m[1]) if m else -1
    print("  ", c, line[-90:] if m else r.stderr[-150:], flush=True)
    return t > cut


a, b = 0, len(C) - 1
print(key, "cut", round(cut, 1), "of", len(C))
if slow(C[a]):
    print("  slow at the first merge")
else:
    if not slow(C[b]):
        print("  not slow at the last")
    while b - a > 1:
        m = (a + b) // 2
        if slow(C[m]):
            b = m
        else:
            a = m
    print(
        "FIRST SLOW",
        key,
        git("log", "-1", "--format=%h %s", C[b]).strip(),
        "| before",
        C[a],
        flush=True,
    )
