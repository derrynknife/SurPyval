exec(open("parts/fallc.py").read().split("for k in K:")[0])
def at(i,r):
    nm,how,x,c,n,fx,s=data(i); f0=x[c==0].min(); w=np.ptp(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: return float(getattr(sp,nm).fit(x,c=c,n=n,how=how,offset=True,fixed={**fx,"gamma":float(f0-r*w)}).res.fun)
        except Exception: return np.nan
import time; T=collections.defaultdict(collections.Counter)
for k in K:
    b=B[k]; r=b.get("r")
    if r is None or b["w"] or r<1 or b["f"] is None: continue
    bin="1-3" if r<3 else "3-10" if r<10 else "10-30" if r<30 else "30-100" if r<100 else ">100"
    a,c1=at(k,10*r),at(k,1000*max(r,10)); falls=a<b["f"]-1e-8 and c1<b["f"]-1e-8; tell=a<=b["f"]+100*2.2e-16*r
    T[b["how"],b["nm"],bin]["falls, silent" if falls else "best there"]+=1
    if tell!=falls: T[b["how"],b["nm"],bin]["test at 10 would be wrong"]+=1; print("differs",k,b["nm"],b["how"],"r %.3g"%r,a-b["f"],c1-b["f"])
[print(*k,dict(v)) for k,v in sorted(T.items())]
