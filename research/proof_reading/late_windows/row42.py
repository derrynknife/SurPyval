"""The Bayesian likelihood row by row against the other, at random parameters: laws, windows, late units, windows at small ages."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J; from surpyval.univariate.competing_risks.parametric._joint_bayes import JointCompetingRisksTarget as T
import sys; sys.path.append(sys.argv[1]); r=np.random.default_rng(20461511); worst=0; inf=0; far=0; tot=0
for q in range(43):
    n=12; lo=r.uniform(.1,9,n); lo[:3]=0; hi=lo+r.uniform(.1,3,n); c=np.r_[2,2,2,r.choice([-1,0,1,2],n-3)]; en=np.where(r.random(n)<.4,lo*r.uniform(.2,1,n),0.); L=r.random(n)<.25; lo[L]+=60; hi[L]+=60; en[L]=60; pt=(c==0)|(c==1); hi[pt]=lo[pt]; k=c==-1; lo[k]=hi[k]
    e=np.where(r.random(n)<.5,"A","B").astype(object); e[c==1]=None; u=(c==2)&(r.random(n)<.2); e[u]=None; e[0]="A"; e[1]="B"; N=r.integers(1,5,n).astype(float); D=[getattr(sp,str(v)) for v in r.choice(["Weibull","LogLogistic","LogNormal"],2)]; t=np.c_[en,np.full(n,np.inf)]; x=np.c_[lo,hi]
    P=np.array([sum(([10**r.uniform(.3,1.2),10**r.uniform(-2.5,1.2)] if d.name!='LogNormal' else [r.uniform(0,2.5),10**r.uniform(-1.3,2)] for d in D),[]) for _ in range(6)])
    tg=T(["A","B"],D,x,c,N,e,t); d=J.prepare(["A","B"],D,x,c,N,e,t); a=tg.log_lik(P); b=[]
    for th in P: d.adapt(th); b.append(-float(J.neg_ll(th,d)))

    if q==42:
        exec(open("one.py").read().split("def par(")[0].split("import json,")[1].join(["import json,",""])); exec("def exact("+open("one.py").read().split("def exact(")[1].split("r=np.random")[0])
        al=tg.unit_log_lik(P); laws=[v.name for v in D]; print("columns",al.shape,"unit counts",tg.unit_counts().tolist())
        for j in range(6):
            th=P[j]
            if abs(a[j]-b[j])<1e-3: continue
            print("point",th.tolist(),"bayes",a[j],"other",b[j]); tot2=0
            for i in range(n):
                k=None if e[i] is None else "AB".index(e[i]); dd=J.prepare(["A","B"],D,x[i:i+1],c[i:i+1],np.ones(1),e[i:i+1],t[i:i+1]); dd.adapt(th); one=-float(J.neg_ll(th,dd)); o=T(["A","B"],D,x[i:i+1],c[i:i+1],np.ones(1),e[i:i+1],t[i:i+1]).log_lik(P[j:j+1])[0]
                try: ex=float(exact([M(float(v)) for v in th],M(max(lo[i] if c[i]!=-1 else en[i],1e-300)),M(hi[i]),int(c[i]),k,M(max(en[i],1e-300)),laws))
                except Exception as err: ex=repr(err)[:50]
                tot2+=N[i]*one; print(i,"c",c[i],e[i],"low %.4f high %.4f entry %.4f n %d"%(lo[i],hi[i],en[i],N[i]),"bayes %.6f other %.6f"%(o,one),"exact",ex)
