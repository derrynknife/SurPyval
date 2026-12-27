"""The Bayesian likelihood row by row against the other, at random parameters: laws, windows, late units, windows at small ages."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J; from surpyval.univariate.competing_risks.parametric._joint_bayes import JointCompetingRisksTarget as T
r=np.random.default_rng(20461511); worst=0; inf=0; far=0; tot=0
for q in range(60):
    n=12; lo=r.uniform(.1,9,n); lo[:3]=0; hi=lo+r.uniform(.1,3,n); c=np.r_[2,2,2,r.choice([-1,0,1,2],n-3)]; en=np.where(r.random(n)<.4,lo*r.uniform(.2,1,n),0.); L=r.random(n)<.25; lo[L]+=60; hi[L]+=60; en[L]=60; pt=(c==0)|(c==1); hi[pt]=lo[pt]; k=c==-1; lo[k]=hi[k]
    e=np.where(r.random(n)<.5,"A","B").astype(object); e[c==1]=None; u=(c==2)&(r.random(n)<.2); e[u]=None; e[0]="A"; e[1]="B"; N=r.integers(1,5,n).astype(float); D=[getattr(sp,str(v)) for v in r.choice(["Weibull","LogLogistic","LogNormal"],2)]; t=np.c_[en,np.full(n,np.inf)]; x=np.c_[lo,hi]
    P=np.array([sum(([10**r.uniform(.3,1.2),10**r.uniform(-2.5,1.2)] if d.name!='LogNormal' else [r.uniform(0,2.5),10**r.uniform(-1.3,2)] for d in D),[]) for _ in range(6)])
    tg=T(["A","B"],D,x,c,N,e,t); d=J.prepare(["A","B"],D,x,c,N,e,t); a=tg.log_lik(P); b=[]
    for th in P: d.adapt(th); b.append(-float(J.neg_ll(th,d)))
    b=np.array(b); tot+=6; g=np.isfinite(b)&np.isfinite(a); inf+=int(np.sum(np.isfinite(a)!=np.isfinite(b))); w=np.max(np.abs(a-b)[g]/np.maximum(1,np.abs(b[g])),initial=0); s=tg.unit_log_lik(P)@tg.unit_counts(); w2=np.max(np.abs(a-s)[g]/np.maximum(1,np.abs(a[g])),initial=0)
    if w>1e-5: j=int(np.nanargmax(np.where(g,np.abs(a-b),0))); print(q,[v.name for v in D],w,np.round(P[j],4).tolist(),a[j],b[j])
    worst=max(worst,w,w2)
print("points",tot,"with far rows",far,"worst relative difference",worst,"finite in one alone",inf)
