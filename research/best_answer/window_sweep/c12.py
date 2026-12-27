import sys; sys.path.insert(0,".")
from sweep import *
from surpyval import ml
for s in(1,2,3):
  for k in({}, {"min_leaf_failures":1,"min_leaf_samples":15}):
    A,B,Z=rows("R",n=60)
    try:
        fs=[ml.RandomSurvivalForest.fit(Z=Z,random_state=s,n_trees=25,**d,**k) for d in(A,B)]
        s_=[np.asarray(f.sf([2.,4,8],Z[:6],grid=True)) for f in fs]; print(s,k,"sf",np.abs(s_[0]-s_[1]).max(),[f.oob_log_likelihood() for f in fs],flush=True)
    except Exception as e: print(repr(e)[:300])
