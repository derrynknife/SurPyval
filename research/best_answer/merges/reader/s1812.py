import sys,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data
k,_=data(1812)
if len(sys.argv)>1: print({a:np.asarray(v).tolist() for a,v in k.items()})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for F in (sp.ExponentialPH,):
        for z in (k["Z"],k["Z"][:,:1]):
            w.clear(); m=F.fit(**dict(k,Z=z)); print(m.maximum,-m.neg_ll(),m.params,[str(q.message)[-420:] for q in w])
