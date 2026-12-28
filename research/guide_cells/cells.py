"""cells.py TREE OUTDIR PAGE..: run a page's jupyter-execute cells in one namespace, a json line for each cell."""

import ast, contextlib, io, json, os, re, sys, time, traceback, warnings
import numpy as np


def cells(path):
    L = open(path, encoding="utf8").read().split("\n")
    i = 0
    while i < len(L):
        m = re.match(r"^(\s*)\.\. jupyter-execute::\s*(\S*)\s*$", L[i])
        if not m:
            i += 1
            continue
        ind, at = len(m[1]), i + 1
        i += 1
        body = []
        while i < len(L) and (
            not L[i].strip() or len(L[i]) - len(L[i].lstrip()) > ind
        ):
            body.append(L[i])
            i += 1
        opts = []
        while body and re.match(r"^\s*:[\w-]+:", body[0]):
            opts.append(body.pop(0).strip())
        import textwrap

        yield at, opts, textwrap.dedent("\n".join(body)).strip("\n") + "\n", m[
            2
        ]


def figures(plt):
    out = []
    for k in plt.get_fignums():
        for ax in plt.figure(k).axes:
            out.append(
                [
                    ax.get_title(),
                    ax.get_xlabel(),
                    ax.get_ylabel(),
                    [t.get_text() for t in ax.texts],
                    [
                        t.get_text()
                        for t in (
                            ax.get_legend().get_texts()
                            if ax.get_legend()
                            else []
                        )
                    ],
                ]
            )
            for l in ax.lines:
                out.append(np.asarray(l.get_xydata(), float).ravel().tolist())
            for c in ax.collections:
                for p in c.get_paths()[:50]:
                    out.append(np.asarray(p.vertices, float).ravel().tolist())
            for p in ax.patches:
                out.append(
                    np.asarray(p.get_path().vertices @ np.eye(2), float)
                    .ravel()
                    .tolist()
                    + list(
                        map(float, p.get_transform().get_matrix().ravel()[:0])
                    )
                )
    plt.close("all")
    return out


def main(tree, outdir, page):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, types
    import surpyval

    assert os.path.abspath(tree) in surpyval.__file__, surpyval.__file__
    np.random.seed(0)
    mod = types.ModuleType("__main__")
    sys.modules["__main__"] = mod
    ns = mod.__dict__
    outs = []

    def show(v):
        if v is None:
            return
        outs.append(repr(v))

    ns["display"] = lambda *a: [show(v) for v in a]
    os.chdir(os.path.join(tree, "docs"))
    f = open(os.path.join(outdir, page.replace("/", "__") + ".jsonl"), "w")
    for at, opts, code, arg in cells(page):
        so, se, err, t = io.StringIO(), io.StringIO(), "", time.time()
        outs.clear()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            try:
                T = ast.parse(code)
                last = None
                if (
                    T.body
                    and isinstance(T.body[-1], ast.Expr)
                    and not code.rstrip().endswith(";")
                ):
                    last = ast.Expression(T.body.pop().value)
                exec(compile(T, f"<cell {at}>", "exec"), ns)
                if last is not None:
                    show(eval(compile(last, f"<cell {at}>", "eval"), ns))
            except BaseException as e:
                err = f"{type(e).__name__}: {e}"
        figs = figures(plt)
        f.write(
            json.dumps(
                [
                    page,
                    at,
                    opts,
                    code[:3000],
                    dict(
                        out=so.getvalue(),
                        show=list(outs),
                        err=err,
                        stderr=se.getvalue(),
                        figs=figs,
                    ),
                    round(time.time() - t, 2),
                ]
            )
            + "\n"
        )
        f.flush()


if __name__ == "__main__":
    main(
        os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    )
