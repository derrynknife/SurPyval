"""Fits with late entry on two trees."""
import sys,time,json,warnings,numpy as np,surpyval as sp
from mine import *
seed,a,b=map(int,sys.argv[1:4]); out=[]
FIT={"W":sp.WeibullAH,"G":sp.AH(sp.Gompertz),"L":sp.LogNormalAH}
def one(tag,f,**k):
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(**k); r=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
        except Exception as e: r=[type(e).__name__,None,str(e)[:120]]
    out.append([*tag,*r,sorted(str(v.message)[:110] for v in w),time.time()-t])
for i in range(a,b):
  for kd in KINDS:
    x,e,c,n,Z=data(seed,i,kd); tl=np.where(e>0,e,-np.inf); w={"w":n} if kd=="weights" else {}
    for k in "WG":
        one([k,kd,i,"tl"],FIT[k],x=x,Z=Z,c=c,tl=tl,**w)
        if i%3==0:
            one([k,kd,i,"none"],FIT[k],x=x,Z=Z,c=c,**w)
            one([k,kd,i,"center"],FIT[k],x=x,Z=Z,c=c,tl=tl,center=True,**w)
            one([k,kd,i,"aliased"],FIT[k],x=x,Z=np.c_[Z,Z[:,:1]*2],c=c,tl=tl,**w)
            one([k,kd,i,"tr"],FIT[k],x=x,Z=Z,c=c,tl=tl,tr=np.full(x.size,x.max()*2),**w)
            one([k,kd,i,"fixed"],FIT[k],x=x,Z=Z,c=c,tl=tl,fixed={"beta_0":0.} ,**w)
    if i%3==0: one(["L",kd,i,"tl"],FIT["L"],x=x,Z=Z,c=c,tl=tl,**w)
json.dump(out,open(sys.argv[4],"w"))
