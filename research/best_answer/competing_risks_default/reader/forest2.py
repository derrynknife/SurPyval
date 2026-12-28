import warnings,hashlib,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); r=np.random.default_rng(1); n=120; Z=r.normal(size=(n,2)); x=np.ceil(r.exponential(np.exp(-Z[:,0]*.4))*6); e=np.array([None if v<.2 else "ab"[int(v>.6)] for v in r.random(n)],dtype=object)
from surpyval.ml.forest.forest import RandomSurvivalForest as F
try: f=F.fit(x,Z,e=e,n_trees=10,leaf_type="non-parametric",random_state=1)
except TypeError as ex:
    import inspect; print(inspect.signature(F.fit)); raise
for nm in("sf","ff","Hf","hf","df","cif"):
    try: v=getattr(f,nm)(np.array([2.,5.,9.]),Z[0],**({"event":"a"} if nm=="cif" else {})); print(nm,np.round(np.asarray(v,float),6).tolist())
    except Exception as ex: print(nm,type(ex).__name__,str(ex)[:140])
print([a for a in dir(f) if "score" in a or "oob" in a or "brier" in a])
