import sys
import numpy as np, warnings
import surpyval.univariate.regression._fit_skeleton as sk
from sets import sample,M
own=sk._without_a_search
def go(k,a,kw):
    out=[]
    for f in (own,lambda*_:None):
        sk._without_a_search=f
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=M[k].fit(a[0],a[1],c=a[2],n=a[3],**kw)
                r=(m.maximum,m.neg_ll(),np.asarray(m.params),m.standard_errors(),m.optimizer)
            except Exception as e: r=(type(e).__name__,str(e))
            out.append((r,sorted(str(v.message) for v in w)))
    return out
def cases(k,s):
    r=np.random.default_rng(1000+s); lg=k!="LPO"
    for rows in ("fail","run","mixed","looks","status"):
      for n in (8,25,80):
        x,Z,c,m=sample(s,rows,n,2,lg)
        yield rows+f"{n} plain",(x,Z,c,m),{}
        g=(np.arange(n)<max(2,n//6)).astype(float)
        c2=np.where(g>0,1,c); yield rows+f"{n} group none failed",(x if x.ndim==1 else np.column_stack([x[:,0],np.where(c2==1,x[:,0],x[:,1])]),np.column_stack([Z[:,:1],g]),c2,m),{}
        yield rows+f"{n} group",(x,np.column_stack([Z[:,:1],g]),c,m),{}
        yield rows+f"{n} near const",(x,Z*[1,1e-9]+[0,1],c,m),{}
        yield rows+f"{n} const",(x,np.column_stack([Z,np.ones(n)]),c,m),{}
        yield rows+f"{n} said",(x,np.column_stack([Z,Z@[1,1]]),c,m),{}
        yield rows+f"{n} sizes",(x,Z*[1e6,1e-6],c,m),{}
        yield rows+f"{n} one out",(x,np.where(np.arange(n)[:,None]==0,Z*300,Z),c,m),{}
        o=np.exp(3*r.normal(size=n)) if lg else 5*r.normal(size=n)
        yield rows+f"{n} other ages",((x.T*o).T if lg else (x.T+o).T,Z,c,m),{}
        yield rows+f"{n} counts",(x,Z,c,np.round(10**r.uniform(0,5,n)).astype(int)),{}
        yield rows+f"{n} rounded",(np.where(c[:,None]==0,np.ceil(x.reshape(n,-1)),x.reshape(n,-1)) if x.ndim>1 else np.ceil(x),Z,c,m),{}
        yield rows+f"{n} many",(x,r.normal(size=(n,min(6,n-1))),c,m),{}
tot=dir_=0; mx=[0]*4
from collections import Counter
C=Counter()
for s in range(int(sys.argv[1]),int(sys.argv[2])):
  for k in M:
    for name,a,kw in cases(k,s):
        (g,wg),(h,wh)=go(k,a,kw); tot+=1
        C[(name.split(" ",1)[1],)+((g[0],h[0]))]+=1
        if len(g)==2 or len(h)==2:
            if g!=h: print(s,k,name,"|",g[:1],h[:1],"direct:",len(g)>2 and g[4],"|",str(g[1])[:80],"|",str(h[1])[:80])
            continue
        dir_+=g[4]=="direct"
        d=g[1]-h[1]
        with np.errstate(all="ignore"),warnings.catch_warnings():
            warnings.simplefilter("ignore")
            se=np.nanmax(np.abs(g[3]/h[3]-1)); pa=np.nanmax(np.abs(g[2]-h[2])/g[3])
        if d>1e-13*max(1,abs(h[1]),np.sum(a[3]))+1e-14 or -d>1e-7 or se>1e-3 or pa>1e-3 or g[0]!=h[0] or wg!=wh or not np.array_equal(np.isnan(g[2]),np.isnan(h[2])) :
            print(s,k,name,g[0],h[0],g[4],"d %.2e se %.1e par %.1e"%(d,se,pa),"WARN" if wg!=wh else "",[w[:90] for w in wg] if wg!=wh else "",[w[:90] for w in wh] if wg!=wh else "",flush=True)
print("total",tot,"direct",dir_)
for i,j in sorted(C.items()): print(i,j)
