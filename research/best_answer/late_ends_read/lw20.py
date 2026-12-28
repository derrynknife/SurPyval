import warnings,time,numpy as np,surpyval as sp,sys; warnings.simplefilter("ignore")
x=[2.,3,5,7,4,8.5]
for nm in("Gumbel","GumbelLEV","Normal","Logistic"):
    for tl in(0.,-np.inf):
        o=[]
        for E in(1e5,1e6,1e8,1e10,1e12,1e13,1e14,1e15,1e16):
            t=time.time(); m=getattr(sp,nm).fit(x,t=np.c_[np.full(6,tl),np.full(6,E)]); o.append("%g:%s"%(E,{"verified":"V","not proven":"np","unverified":"U","no finite maximum":"NONE"}.get(m.maximum,m.maximum)))
        print(nm,"tl %g"%tl,*o,flush=True)
