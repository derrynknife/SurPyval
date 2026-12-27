from sweep import *
import surpyval as sp,sys,inspect
G=np.array([2.,3,4,5,6,8,10,12])
def curve(m,z=None):
    for a in((G,),(G,np.zeros((1,z)) if z else None),(G,np.zeros(z) if z else None)):
        try:
            v=np.ravel(np.asarray(m.sf(*a),float))
            return v
        except Exception: pass
    return np.array([])
def nums(m,z=0):
    v=[]
    for q in("params","beta","coef","coefficients","theta","neg_ll","log_likelihood","log_lik"):
        w=getattr(m,q,None)
        if w is None: continue
        try: w=w() if callable(w) else w; v.append(np.ravel(np.asarray(w,float)))
        except Exception: pass
    v.append(curve(m,z)); return np.concatenate(v) if v else np.array([])
