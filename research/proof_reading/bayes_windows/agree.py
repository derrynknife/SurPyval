"""Bayesian and other likelihood, row by row, at random parameters: ordinary and late rows, windows, unknown causes; five laws, two or three causes; shapes near 0 apart."""
import sys,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J; from surpyval.univariate.competing_risks.parametric._joint_bayes import JointCompetingRisksTarget as T
small=sys.argv[1]=="small"; r=np.random.default_rng(20461901+small); rec=[]
for q in range(500):
    m=int(r.choice([2,2,3])); ks=list("ABC"[:m]); D=[getattr(sp,str(v)) for v in r.choice(["Weibull","LogLogistic","LogNormal"] if small else ["Weibull","LogLogistic","LogNormal","Weibull","Gumbel","Normal"],m)]; n=10
    lo=r.uniform(.1,9,n); lo[:2]=0; hi=lo+10**r.uniform(-2,.6,n); c=np.r_[2,2,r.choice([-1,0,1,2,2],n-2)]; en=np.where(r.random(n)<.3,lo*r.uniform(.2,1,n),0.); L=(r.random(n)<.4)&(np.arange(n)>1); F=float(r.choice([20,60,300])); lo[L]+=F; hi[L]+=F; en[L]=F; pt=(c==0)|(c==1); hi[pt]=lo[pt]; k=c==-1; lo[k]=hi[k]; e=np.array([ks[int(v)] for v in r.integers(0,m,n)],dtype=object); e[:m]=ks; c[2:m]=2; hi[2:m]=np.maximum(hi[2:m],lo[2:m]+.1); e[c==1]=None; u=(c==2)&(r.random(n)<.15)&(np.arange(n)>=m); e[u]=None
    lo2=np.where(c==-1,hi,lo); x=np.c_[lo2,hi]; t=np.c_[en,np.full(n,np.inf)]; th=[]
    for d in D: s=10**(r.uniform(-3,-1) if small else r.uniform(-.2,1.3)); a=10**r.uniform(.3,1.2); th+=[a,s] if d.name in("Weibull","LogLogistic") else [np.log(a),1.3/s] if d.name=="LogNormal" else [a,a/s]
    th=np.array(th); tg=T(ks,D,x,c,np.ones(n),e,t); al=tg.unit_log_lik(th[None]); 
    if al.shape[1]!=n: continue
    for i in range(n):
        s=slice(i,i+1); d=J.prepare(ks,D,x[s],c[s],np.ones(1),e[s],t[s]); d.adapt(th); b=-float(J.neg_ll(th,d)); a=float(T(ks,D,x[s],c[s],np.ones(1),e[s],t[s]).log_lik(th[None])[0]); far=bool(J.far_rows(d.lives(J.split(th,d.sizes)),d.table).any()); rec.append((abs(a-b) if np.isfinite(a) and np.isfinite(b) else (0 if a==b else np.inf),far,int(c[i]),e[i],a,b,[v.name for v in D],th.round(4).tolist(),x[i].tolist(),en[i]))
for nm,S in (("far rows",[v for v in rec if v[1]]),("others",[v for v in rec if not v[1]])):
    d=np.array([v[0] for v in S]); print(nm,len(S),"over 1e-8",np.sum(d>1e-8),"over 1e-4",np.sum(d>1e-4),"over .01",np.sum(d>.01),"one infinite",np.sum(np.isinf(d)),"both infinite",sum(not np.isfinite(v[4]) and v[4]==v[5] for v in S))
    for v in sorted(S,key=lambda v:-v[0])[:6]: print("   %.1e"%v[0],"c",v[2],v[3],"bayes %.8g other %.8g"%(v[4],v[5]),v[6],v[7],v[8],"entry %.4g"%v[9])
