"""When does the second search of ``ParametricPanelMultiState`` end higher,
what had the first said, and after how many steps is it known? A line of JSON
for each fit. Arguments: clock, seed, seconds."""

import json
import sys
import time

import numpy as np

import surpyval as sp
from surpyval.multistate import _joint, parametric_panel

sys.path.insert(0, "research/best_answer/multistate")
from split_time import MOVES, sample  # noqa: E402

ENDS: list = []


def main():
    clock, seed, seconds = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    base = parametric_panel._PanelFit
    real = base.__dict__["_search"].__func__

    def search(cls, pdata, fitters, clock, models, *args, **kwargs):
        after = {}
        if ENDS:
            lik = cls._likelihood(pdata, fitters, clock)
            at = models
            for steps in (5, 5, 10, 10):
                began = time.perf_counter()
                if clock == "forward":
                    lik.plan(at)
                part = _joint.fit(
                    at,
                    lik.neg_ll,
                    "x",
                    covariance=False,
                    central=True,
                    steps=steps,
                )
                at = part.models
                took = time.perf_counter() - began
                done = sum(v[2] for v in after.values()) + steps
                after[done] = (part.neg_ll, took, steps)
        began = time.perf_counter()
        joint = real(cls, pdata, fitters, clock, models, *args, **kwargs)
        ENDS.append(
            {
                "f": joint.neg_ll,
                "said": joint.maximum,
                "s": time.perf_counter() - began,
                "steps": joint.steps,
                "after": after,
            }
        )
        return joint

    base._search = classmethod(search)
    rng, began = np.random.default_rng(seed), time.time()
    while time.time() - began < seconds:
        x, _, s, i = sample(rng, "shapes")
        # (with a way back a fit on the reset clock takes minutes)
        back = clock == "forward" and rng.random() < 0.5
        moves = MOVES if back else [MOVES[0], *MOVES[2:]]
        ENDS.clear()
        try:
            sp.ParametricPanelMultiState.fit(
                x, s, i, transitions=moves, dist=sp.Weibull, clock=clock
            )
        except ValueError:
            continue
        print(json.dumps(ENDS), flush=True)


if __name__ == "__main__":
    main()
