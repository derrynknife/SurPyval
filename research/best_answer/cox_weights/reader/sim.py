"""Coverage of the 95% log-log bounds of S(t|z=1) at the median, 5 at risk and last age.  SEED REPS N KIND"""
import sys,warnings,numpy as np,surpyval as sp; from scipy.optimize import minimize_scalar; warnings.simplefilter("ignore")
seed,R,N,kind=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; r=np.random.default_rng([seed,2508])
def draw(n):
    z=(np.arange(n)%2).astype(float); g=np.exp(.7*z); w=np.exp(r.normal(size=n))
    if kind=="tell": q=r.random(n)<.5; w=np.where(q,3.,1.); g=g*np.where(q,1.6,.4)
    x=r.exponential(1/g); c0=r.exponential(3,n); return np.minimum(x,c0),z[:,None],(c0<x).astype(int),w
if kind=="tell": x,z,c,w=draw(400000); M=sp.CoxPH.fit(x,z,c=c,w=w); true=lambda t:float(np.ravel(M.sf([t],Z=[1.]))[0])
else: true=lambda t:np.exp(-np.exp(.7)*t)
H=np.zeros(3); T=np.zeros(3); sc=0
for s in range(R):
    x,z,c,w=draw(N); m=sp.CoxPH.fit(x,z,c=c,w=w); e=np.sort(x[c==0]); five=np.sort(x)[-5]; ts=[e[len(e)//2],e[e<=five][-1],e[-1]]
    for k,t in enumerate(ts):
        b=np.ravel(m.cb([t],Z=[1.])); v=true(t)
        if np.isfinite(b).all(): T[k]+=1; H[k]+=b[0]<=v<=b[1]
    if s<20: sc=max(sc,np.max(np.abs(np.ravel(sp.CoxPH.fit(x,z,c=c,w=w*1e4).cb(ts[:2],Z=[1.]))-np.ravel(m.cb(ts[:2],Z=[1.])))))
print(kind,N,"median, 5 at risk, last:",(H/T).round(3),"weights x 1e4 move a bound by",sc)
