import sys,time; sys.argv=["x","0","1"]; sys.path.insert(0,"parts")
from sp import *
T=[]
for i in range(1400):
    nm=list(NM)[i%7]
    if nm not in("BirnbaumSaunders","Uniform","Normal","Weibull"): continue
    x,c,n,w,off,fix,unit=data(i,nm); kw={}
    if np.isfinite(w[0]): kw["tl"]=w[0]
    if np.isfinite(w[1]): kw["tr"]=w[1]
    t=time.time()
    try: s=getattr(sp,nm).fit(x,c,n,how="MPS",offset=off,fixed=fix or None,**kw).maximum
    except Exception as e: s=type(e).__name__
    T.append((round(time.time()-t,2),i,nm,s,off,w!=(-INF,INF),list(fix)))
print(sp.__file__,sum(a[0] for a in T),sorted(T,reverse=True,key=lambda a:a[0])[:5])
