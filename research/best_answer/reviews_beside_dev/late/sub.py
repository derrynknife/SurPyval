import numpy as np,warnings,surpyval as sp
def same(n): C=type("Same",(type(getattr(sp,n)),),{}); C.__module__="users"; return C(n if 0 else "Same")
D={"one interval":dict(xl=[3,3,3],xr=[4,4,4]),"two intervals sharing none":dict(xl=[1,1,4],xr=[2,2,5]),"left only":dict(x=[3,4,5],c=[-1,-1,-1]),"all equal":dict(x=[5,5,5]),"late, one age":dict(x=[5,6,7],tl=[4.9,5.9,6.9]),"offset ivl":dict(xl=[3,3,3],xr=[4,4,4],offset=True),"wide windows":dict(x=[5.,6.,9.],tl=[1.,1,1],tr=[10.,10,10]),"ordinary":dict(x=[3,5,8,13],c=[0,0,1,0])}
for n in("Weibull","LogNormal","Normal","Gamma","Exponential"):
  for k,kw in D.items():
    o=[]
    for d in (getattr(sp,n),same(n)):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=d.fit(**kw); o.append("%s %s W%s"%(np.array2string(np.asarray(m.params,float),precision=4),m.maximum,[str(w.message)[:45] for w in W]))
            except Exception as e: o.append("REF "+str(e)[:60])
    print(n,k,"|",o[1].replace("Same",n),"" if o[0]==o[1].replace("Same",n) else "  <> own: "+o[0],flush=True)
