import sys, warnings, traceback, time, numpy as np, surpyval as sp
from data import one
from run import arrays

for s in map(int, sys.argv[1:]):
    n, k, c = one(s)
    d = getattr(sp, n)
    print(
        "\n",
        s,
        n,
        k,
        {
            a: (
                np.round(v, 8).tolist()
                if isinstance(v, list) and len(v) < 20
                else v if not isinstance(v, list) else f"{len(v)} values"
            )
            for a, v in c.items()
        },
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.time()
        try:
            m = d.fit(**arrays(c, d, "one"))
            print(
                "  ",
                m.maximum,
                m.params,
                m.f0,
                m.lfp_p,
                m.gamma,
                -m.neg_ll(),
                "%.1fs" % (time.time() - t),
            )
            try:
                print("   se", m.standard_errors())
            except Exception as e:
                print("   se", str(e)[:200])
        except Exception as e:
            print("  ", type(e).__name__, str(e)[:300])
            print(
                "   ",
                [f.name for f in traceback.extract_tb(e.__traceback__)][-5:],
            )
    for v in w:
        if "Output" not in str(v.message):
            print("   W", str(v.message)[:260])
