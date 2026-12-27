"""(1) the simulation's design on the data's own ages is the fit's line, on random
data with ties and counts; (2) without on_d_is_0 the pivots are dev's to the bit;
(3) where no two rows share an age, with it too."""
import warnings,numpy as np,surpyval as sp; from collections import Counter
from surpyval.univariate.parametric import _pivotal as P,_pivotal_dev as Q
warnings.simplefilter("ignore"); H=["Nelson-Aalen","Blom","Median","ECDF","Kaplan-Meier","Weibull","Mean","Fleming-Harrington","Modal","Midpoint","Benard","Beard","Hazen","Gringorten","None","Tukey","DPW","ECDF_Adj","Turnbull","Larsen"]
def line(m,mod):
    f=mod._family(m); d=mod._design(m,f); x,c,n=(np.asarray(m.data[k]) for k in "xcn"); o=np.lexsort((c,x)); t=np.repeat(x[o],n[o])[d.ranks].astype(float); y=d.y
    if f.origin: r=(t@y)/(t@t) if d.rr=="y" else (y@y)/(t@y); return np.array([-np.log(r),1.])
    z=np.log(t) if f.log_time else t; zc,yc=z-z.mean(),y-y.mean(); b=(zc@zc)/(zc@yc) if d.rr=="y" else (zc@yc)/(yc@yc); return np.array([z.mean()-b*y.mean(),b])
C=Counter(); worst=0; bad=[]
for seed in range(3000):
    r=np.random.default_rng([seed,130]); n=int(r.integers(3,14)); tie=r.choice(["none","running","failures"]); x=np.round(r.weibull(1.5,n)*30+1,2 if tie=="none" else 0); c=(r.random(n)<r.choice([0,.3,.6]))*1
    if tie=="running":
        u=np.unique(x[c==0]); x=x.copy(); nf=(c==0).sum(); x[c==0]=np.unique(np.round(r.random(400)*60)+1)[r.permutation(40)[:nf]]
    w=r.integers(1,4,n) if r.random()<.5 else np.ones(n,int)
    if tie!="failures": w=np.where(c==0,1,w)
    if (c==0).sum()<2: continue
    D=(sp.Weibull,sp.Exponential,sp.LogNormal,sp.Normal,sp.Gumbel)[seed%5]; h=H[int(r.integers(len(H)))]; rr=str(r.choice(["x","y"])); on=bool(r.random()<.7)
    try: m=D.fit(x,c=c,n=w,how="MPP",rr=rr,heuristic=h,on_d_is_0=on)
    except Exception as e: C["fit refused"]+=1; continue
    try: a=P.pivots(m,40,3)
    except Exception as e: C["pivotal refused "+str(e)[:50]]+=1; continue
    m.__dict__.pop("_pivotal_draws",None)
    b=Q.pivots(m,40,3); same=np.array_equal(a.b,b.b,equal_nan=True) and np.array_equal(a.u,b.u,equal_nan=True); distinct=len(np.unique(x))==n and w.max()==1
    if (not on or distinct) and not same: bad.append(("differs from dev",seed,on,distinct,h))
    C[("on" if on else "off",tie,"as dev" if same else "changed")]+=1
    if tie!="failures":
        e=np.max(np.abs(line(m,P)-np.array(P._ub_hat(m,P._family(m))))/np.maximum(1,np.abs(P._ub_hat(m,P._family(m))))); worst=max(worst,e)
        if e>1e-8: bad.append(("not the fit's line",seed,on,tie,h,rr,D.name,e,x.tolist(),c.tolist(),w.tolist()))
print(dict(C)); print("fit's own line off by at most",worst,len(bad)); [print(b) for b in bad]
