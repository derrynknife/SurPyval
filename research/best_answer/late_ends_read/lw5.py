import warnings,numpy as np,surpyval as sp
x=[2.,3,5,7,4,9]; c=[0,0,1,0,0,1]
for nm in("Normal","Logistic","Gumbel","GumbelLEV","Weibull","LogNormal"):
    for tag,k in(("windows",dict(tl=0,)),("some windows",{}),("no failure age",None)):
        o=[]
        for E in(np.inf,1e12,1e15,1e16,1e17,1e18,1e30):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    if k is None: m=getattr(sp,nm).fit(xl=[0,2,0,3,1,5],xr=[2,np.inf,3,np.inf,4,np.inf],n=[3,7,4,6,5,5],tr=E)
                    else: m=getattr(sp,nm).fit(x,c=c,tr=[E if tag=="windows" or i%2 else np.inf for i in range(6)],**k)
                    s=m.standard_errors(); o.append("%g: %s se %s %s"%(E,m.maximum,np.round(s,3) if s is not None else s,[str(i.message)[:60] for i in w]))
                except Exception as e: o.append("%g %r"%(E,e))
        print(nm,tag,*o,sep="\n    ")
