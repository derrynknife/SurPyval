"""Where the two trees differ: both answers by the likelihood of the tree on the path. And the issue's example."""
import json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
for f in ("c2","cs"):
    for i,law,a,b,(x,e,c),na,nb in json.load(open(f+"_diff.json")):
        ks=sorted(a); D=getattr(sp,law); x=np.array(x); c=np.array(c); k=c==2; d=J.prepare(ks,[D]*len(ks),x,c,np.ones(len(c)),np.array(e,dtype=object),np.array([[-np.inf,np.inf]]*len(c)))
        v=[]
        for p in (a,b): th=np.concatenate([p[k] for k in ks]).astype(float); d.adapt(th); v.append(float(J.neg_ll(th,d)))
        print(f,i,law,"at the old end",v[0],"at the new end",v[1],"| reported",na,nb)
