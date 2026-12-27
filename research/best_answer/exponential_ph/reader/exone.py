import sys,numpy as np; sys.argv=["x"]; exec(open("../wt/exall.py").read().split('if __name__=="__main__"')[0])
from surpyval.univariate.regression import _every_peak as E, _fit_skeleton as F
o=E.peaks_of
def spy(*a,**k):
    q=o(*a,**k); print("   peaks_of ->",None if q is None else ([ (np.round(t.params,4).tolist(),round(t.log_likelihood,6)) for t in q],"highest",q.highest,"limit",q.limit,"to_go_to",q.to_go_to)); return q
F.peaks_of=spy
for s in (852,1159,939,1275):
    k=data(s); name=list(E_)[(0,0,1,2,3)[(s//4)%5]]; print(s,name,{q:np.asarray(v).tolist() for q,v in k.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); m=E_[name][0].fit(**k); print("  ",m.maximum,-m.neg_ll()); c=m.maximum_check(); print("   check:",str(c).replace("\n"," / ")[60:420])
