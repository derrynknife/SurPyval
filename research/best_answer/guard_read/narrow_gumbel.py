import re

s = open("../rd/research/best_answer/guard_read/two_tests.py").read()
i = s.index('print("-- Hypo')
j = s.index('print("-- Gumbel')
exec(s[:i] + s[j:].split("base = bestk")[0])
lim = 11 * L(mp.mpf(11) / 44) + 33 * L(mp.mpf(33) / 44)
print("one age, 11 of 44 last:", mp.nstr(lim, 15))


def prof(s_):
    f = lambda m: gum(m, s_)
    lo, hi = mp.mpf(3) - 5 * s_, mp.mpf(3) + 5 * s_
    # the place where H(3) is near log 4
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(a) < f(b):
            lo = a
        else:
            hi = b
    return f(lo), lo


for sg in (
    "1.5",
    "1",
    "0.8",
    "0.7",
    "0.6",
    "0.5",
    "0.45",
    "0.4",
    "0.35",
    "0.3",
    "0.25",
    "0.2",
    "0.15",
    "0.1",
    "0.05",
):
    v, m = prof(mp.mpf(sg))
    print(
        "sigma",
        sg,
        "mu",
        mp.nstr(m, 8),
        "above the limit",
        mp.nstr(v - lim, 8),
    )
