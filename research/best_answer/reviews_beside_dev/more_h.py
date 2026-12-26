import time,warnings,numpy as np
def grab(call):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=call(); v=v if isinstance(v,(str,dict)) else np.round(np.asarray(v,float),9).ravel().tolist(); e=None
        except Exception as x: v=None; e=type(x).__name__+": "+str(x)[:250]
    return dict(v=v,e=e,w=[str(q.message)[:200] for q in w],sec=time.perf_counter()-t)
