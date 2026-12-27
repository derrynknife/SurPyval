"""Windows that begin a few last digits before the age: two ages, one rounded log.  Rounding / allowance."""
import sys; sys.argv=["x","0","0"]; exec(open("../wt/lceil2.py").read().split("low=Counter()")[0]); w={}
for seed in range(400):
    r=np.random.default_rng([seed,143]); n=6; x=np.exp(r.uniform(12,12+r.choice([.01,1,8]),n)); c=np.full(n,2) if seed%2 else r.choice([0,1,2],n); tl=x.copy()
    for _ in range(int(r.integers(1,12))): tl=np.nextafter(tl,0)
    D=dict(x=np.c_[x,np.where(c==2,x*1.5,x)],c=c,n=np.ones(n)*100,tl=tl,tr=np.full(n,inf)); A=P.ages_of(sp.LogLogistic,sp.SurpyvalData(**D))
    f=own(D,A); s=C._sum_of(A,.1); b=np.exp(r.uniform(-1,12,3)); a=r.uniform(-1,1,3)*(b*.6+3); z=np.full(3,1e-14); top,mid=C._over_boxes(s,b,z*b,a,z); al=C._allowed(s,b,np.abs(a))
    for i in range(3):
        v=f(b[i],M(float(a[i]))+M(float(b[i]))*M(.1)); g=(seed%2,int(np.log10(b[i])) if b[i]>1 else 0); q=abs(float(M(float(mid[i]))+M(float(al[i]))-v))/al[i]; w[g]=max(w.get(g,(0,)),(round(q,3),float(al[i])))
print(*sorted(w.items()),sep="\n")
import warnings; warnings.simplefilter("ignore")
for K in (dict(x=[2,3,4,5.],tl=[2,1,1,1]),dict(x=[2,3,4,5.],tr=[9,9,9,5]),dict(x=[2,3,4,5.],tr=[2,3,4,5.])):
    try: m=sp.LogLogistic.fit(**K); print(K,m.maximum,m.params)
    except Exception as e: print(K,type(e).__name__,str(e)[:110])
