"""Rules for the starts of a fit with misclassified states, read from the files
of `hidden_policies.py`: how often each is short, and what it costs."""

import sys, pickle, itertools
import numpy as np

for f in sys.argv[1:]:
    sets = pickle.load(open(f, "rb"))
    n = len(sets)
    names = list(sets[0])
    best = np.array([min(v[4] for v in s.values()) for s in sets])
    end = {k: np.array([s[k][4] for s in sets]) for k in names}
    full = {k: np.array([s[k][5] for s in sets]) for k in names}
    print(
        f.split("/")[-1],
        "sets",
        n,
        "each start alone, short by > 0.1:",
        {k: int(np.sum(end[k] > best + 0.1)) for k in names},
    )
    base = full["today"].mean()

    def show(label, val, cost):
        print(
            f"  {label:42s} short {int(np.sum(val > best + .1)):3d}  >0.01 {int(np.sum(val > best + .01)):3d} calls x{cost.mean() / base:.2f}"
        )

    show("today", end["today"], full["today"])
    show("default", end[""], full[""])
    for group in (
        ["", "0", "1"],
        ["", "0", "1", "01"],
        ["", "0", "1", "slow"],
        ["", "r0", "r1"],
        ["", "01"],
        ["", "0", "1", "01", "slow", "slow0", "slow1", "slow01"],
    ):
        show(
            "all of " + ",".join(g or "d" for g in group),
            np.min([end[g] for g in group], 0),
            np.sum([full[g] for g in group], 0),
        )
        for col, lab in ((0, 8), (2, 20)):
            scr = np.array([[s[g][col] for g in group] for s in sets])
            c = np.sum([[s[g][col + 1] for g in group] for s in sets], 1)
            order = np.argsort(scr, axis=1)
            for keep in (1, 2):
                pick = order[:, :keep]
                val = np.array(
                    [
                        min(sets[i][group[j]][4] for j in pick[i])
                        for i in range(n)
                    ]
                )
                cost = c + np.array(
                    [
                        sum(sets[i][group[j]][5] for j in pick[i])
                        for i in range(n)
                    ]
                )
                show(f"   {lab} steps each, best {keep} on", val, cost)
