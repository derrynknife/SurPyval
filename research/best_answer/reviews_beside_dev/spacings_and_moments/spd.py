import sys; sys.argv=["x","0","1"]; sys.path.insert(0,"parts")
from sp import *
for i in range(1400):
    nm=list(NM)[i%7]; x,c,n,w,off,fix,unit=data(i,nm); kw={}
    if np.isfinite(w[0]): kw["tl"]=w[0]
    if np.isfinite(w[1]): kw["tr"]=w[1]
    try: m=getattr(sp,nm).fit(x,c,n,how="MPS",offset=off,fixed=fix or None,**kw)
    except Exception as e: print(i,nm,type(e).__name__,str(e)[:100]); continue
    k=m.maximum_check(); print(i,nm,[float(v).hex() for v in m.params],float(getattr(m,"gamma",0) or 0),m.optimizer,"|",m.maximum,k.status,k.theorem,k.gap,"win",w!=(-INF,INF),"off",off,"fix",list(fix),"m",len(x),k.why)
