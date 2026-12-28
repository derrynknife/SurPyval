"""solve() beside the kinds of data: does a direct fit ever meet a window?"""
import sys,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data; warnings.simplefilter("ignore")
import surpyval.univariate.regression._fit_skeleton as F
o=F.solve; seen=[]
def s(*a,**k): r=o(*a,**k); seen.append(r is not None); return r
F.solve=s; c={}
for q in range(0,400):
    k,_=data(q); win=k.get("tl") is not None and np.any(k["tl"]>0) or k.get("tr") is not None and np.any(np.isfinite(k["tr"]))
    for w in (0,1):
        kk=dict(k) if w else {a:b for a,b in k.items() if a not in("tl","tr")}
        for nm,f in(("PH",sp.WeibullPH),("AFT",sp.WeibullAFT)):
            seen.clear()
            try: lab=f.fit(**kk).maximum
            except Exception as e: lab=type(e).__name__
            z=(nm,"windows" if w and win else "none",any(seen)); c.setdefault(z,{}); c[z][lab]=c[z].get(lab,0)+1
for x in c.items(): print(*x)
