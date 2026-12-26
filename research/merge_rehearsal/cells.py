"""cells.py PAGE...: run every ``.. jupyter-execute::`` cell of a page, in order, in one
namespace, and print each that fails (then go on)."""

import re, sys, io, contextlib, textwrap, warnings, os, time
import matplotlib

matplotlib.use("Agg")


def cells(path):
    L = open(path).read().split("\n")
    i = 0
    while i < len(L):
        m = re.match(r"^(\s*)\.\. jupyter-execute::\s*$", L[i])
        if not m:
            i += 1
            continue
        ind = len(m[1])
        j = i + 1
        opts = {}
        while j < len(L) and re.match(r"^\s+:[\w-]+:", L[j]):
            opts[L[j].strip().split(":")[1]] = 1
            j += 1
        k = j
        while k < len(L) and (
            not L[k].strip() or len(L[k]) - len(L[k].lstrip()) > ind
        ):
            k += 1
        yield j + 1, opts, textwrap.dedent("\n".join(L[j:k]))
        i = k


for page in sys.argv[1:]:
    ns = {"__name__": "__main__"}
    bad = 0
    n = 0
    t = time.time()
    os.chdir(os.path.dirname(os.path.abspath(page)))
    warnings.resetwarnings()
    warnings.simplefilter("default")
    for line, opts, code in cells(os.path.basename(page)):
        n += 1
        code = "\n".join(
            "pass" if l.startswith("%") else l for l in code.split("\n")
        )
        try:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                exec(compile("\n" * (line - 1) + code, page, "exec"), ns)
        except Exception as e:
            if "raises" in opts:
                continue
            import traceback

            at = [
                f.lineno
                for f in traceback.extract_tb(e.__traceback__)
                if f.filename == page
            ]
            src = (
                open(os.path.basename(page))
                .read()
                .split("\n")[at[-1] - 1]
                .strip()
                if at
                else ""
            )
            bad += 1
            print(
                f"{os.path.basename(page)}:{at[-1] if at else line}: {type(e).__name__}: {str(e)[:120]} | {src[:140]}",
                flush=True,
            )
        import matplotlib.pyplot as plt

        plt.close("all")
    print(
        f"-- {os.path.basename(page)}: {n} cells, {bad} failed, {time.time()-t:.0f} s",
        flush=True,
    )
