from sweep import *
from s3h import *
import surpyval as sp,sys,pandas as pd
T=np.array([2.,3,4,5,6,8,10,12])
N=lambda f,z=0:(lambda d:(lambda m:(m,nums(m,z),None,None))(f(d)))
def flat(r):
    v=[]
    def go_(o):
        if isinstance(o,dict): [go_(q) for q in o.values()]
        elif isinstance(o,pd.DataFrame): [go_(o[c]) for c in o.columns]
        elif isinstance(o,(list,tuple)) : [go_(q) for q in o]
        elif isinstance(o,(str,bytes)) or o is None: pass
        else:
            try: v.append(np.ravel(np.asarray(o,float)))
            except Exception: pass
    go_(r); return np.concatenate(v) if v else np.array([np.nan])
X_=lambda d:{a:b for a,b in d.items() if a!="x"}
