"""The check in publish.yml on made-up tables of jobs. Run at the root."""
import pathlib, subprocess, sys, tempfile, textwrap

t = pathlib.Path(".github/workflows/publish.yml").read_text()
code = textwrap.dedent(
    t.split("<<'PY'\n", 1)[1].split("\n          PY\n", 1)[0]
)
H, O = "b" * 40, "a" * 40


def J(n, c, run, sha=H):
    at = f"2026-12-28T12:0{run}:00Z"
    return [n, "completed", c, at, run, "1", sha, "head" if sha == H else "same"]


def run(name, rows):
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, "jobs.tsv").write_text(
            "".join("\t".join(r) + "\n" for r in rows)
        )
        p = subprocess.run(
            [sys.executable, "-", "7", "2"],
            input=code, text=True, capture_output=True, cwd=d,
        )
    last = (p.stderr or p.stdout.splitlines()[-1]).strip()[:200]
    print(name, "->", "published" if p.returncode == 0 else "refused", "|", last)


full = [f"surpyval_ci (3.12, {k}/12)" for k in range(1, 13)] + ["pymc", "lint"]
smoke = ["calibration / calibration (smoke-1)"]
push = [f"surpyval_ci (3.12, quick {k}/4)" for k in range(1, 5)]
push += ["pymc (quick)", "lint"]
green = [J(n, "success", "2") for n in full + smoke]
cut = [J(n, "cancelled" if "5/12" in n else "success", "2") for n in full + smoke]
run("all green", green)
run("a push is the latest", [J(n, "success", "1") for n in full + smoke]
    + [J(n, "success", "2") for n in push] + [J("calibration", "skipped", "2")])
run("a part out of time, a push green", [J(n, "success", "1") for n in push] + cut)
run("a part out of time, passed at a head with other recorded times",
    [J(n, "success", "1", O) for n in full] + cut)
