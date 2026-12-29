"""Today's likelihood-ratio search with only the nodes changed: written down
where the 7-point grid and the 5-point one agree (``AGREE`` an item), found by
the mode search where not. By patching the package for the run."""

import sys
import time
import warnings

import autograd
import numpy as np

import surpyval as sp
from in_package import fits, written_down
from surpyval.univariate.joint import _bounds, _gradient
from surpyval.univariate.joint import _likelihood as lk

AGREE = 1e-4
COUNT = {"written": 0, "searched": 0, "slopes": 0, "old slopes": 0}
old = lk.settled_nodes, lk.near_nodes, _gradient.neg_ll_gradient, lk.find_modes


def patch(on):
    if not on:
        lk.settled_nodes, lk.near_nodes, _gradient.neg_ll_gradient, lk.find_modes = old
        return

    def settled(theta, model, arrays, starts, far=False, beyond=np.inf):
        before = lk.unsettled_searches()
        lk.find_modes = lambda th, at, items, *a, **k: written_down(lk.numeric_theta(th), at, items)
        try:
            at, found, placed = old[0](theta, model, arrays, starts, far, beyond)
            good = placed.grid <= AGREE and placed.error <= lk.AGE_TOL and placed.value < beyond
        except (ValueError, np.linalg.LinAlgError):
            good = False
        finally:
            lk.find_modes = old[3]
        if good:
            COUNT["written"] += 1
            return at, (found, "written"), placed
        lk._UNSETTLED.count = before
        COUNT["searched"] += 1
        return old[0](theta, model, arrays, starts, far, beyond)

    def slopes(own, internal, model, arrays, modes, size, bounds):
        if modes[1] != "written":
            COUNT["old slopes"] += 1
            return old[2](own, internal, model, arrays, modes, size, bounds)
        COUNT["slopes"] += 1
        nodes = tuple(lk.nodes_at(None, model, arrays, modes[0]))
        return autograd.grad(lambda o: lk.neg_ll_at(internal(o), model, arrays, nodes))(own)

    lk.settled_nodes, lk.near_nodes, _gradient.neg_ll_gradient = settled, lambda *a: None, slopes
    # (what is kept between points is a mode search's)
    lk.Placed.sure = property(lambda self: False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    want = sys.argv[1].split(",")
    sure = lk.Placed.sure
    for name, fitter, data in fits():
        if name not in want:
            continue
        for what in ("param_cb", "cb"):
            out = []
            for new in (False, True):
                lk.Placed.sure = sure
                patch(new)
                COUNT.update(dict.fromkeys(COUNT, 0))
                patch(False)
                m = fitter.fit(**data)
                patch(new)
                t0 = time.time()
                if what == "param_cb":
                    effect = [p for p in m.parameter_names if "effect" in p][0]
                    b = m.param_cb(effect, method="lr")
                else:
                    b = m.cb([400.0], Z=[1.0], method="lr")
                out.append((np.ravel(b), time.time() - t0))
                patch(False)
            print(f"{name:10} {what:8} {out[0][1]:.1f} s -> {out[1][1]:.1f} s; ends {out[0][0]} apart {np.abs(out[0][0]-out[1][0]).max():.0e}; {COUNT}", flush=True)
