import sys,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data
import surpyval.univariate.regression._fit_skeleton as F
o=F._back_from_a_limit
def spy(v,starts,climb,settled):
    print("held",v.maximum,-v.res.fun)
    for s in starts():
        f=climb(s); h=settled(f,s); print(" climb ends",-f.fun,"judged:",None if h is None else (h.maximum,-h.res.fun))
    return o(v,starts,climb,settled)
F._back_from_a_limit=spy; warnings.simplefilter("ignore"); k,_=data(1849); m=sp.WeibullAFT.fit(**k); print(m.maximum,-m.neg_ll())
