"""The narrower rule: a gauge's start is brought down to 1e3 a step only where
the fit it comes from has run past 1e6 a step."""
import numpy as np
import surpyval.degradation.process_models as pm
old=pm.capped_start
def capped(alpha,beta,dt,most=pm.MOST_SHAPE):
    if most==pm.MOST_GAUGE_SHAPE and not alpha*np.mean(dt)>pm.MOST_SHAPE*(1-1e-9): return alpha,beta
    return old(alpha,beta,dt,most)
pm.capped_start=capped
