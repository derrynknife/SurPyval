"""Coverage, residuals alone and as now, and the mean of the variance beside the true one.  SEED REPS N KIND"""
import sys,warnings,numpy as np,surpyval as sp; from surpyval.univariate.regression.additive_hazards import aalen_additive as A; warnings.simplefilter("ignore")
seed,R,N,kind=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; r=np.random.default_rng([seed,2504]); med=np.log(2)/1.5*.7
H={k:[0,0] for k in("med","last")}; T=0; asi=[0,0]; D=[]; Va=[]; Vb=[]; frac=[]
for s in range(R):
    z=(np.arange(N)%2).astype(float) if kind!="num" else r.random(N); lam=1+z; w=np.exp(r.normal(size=N))
    if kind=="tell": t=np.arange(N)//2%2; w=np.where(t==0,3.,1.); lam=lam*np.where(t==0,1.6,.4)
    x=r.exponential(1/lam); c0=r.exponential(3,N); c=(c0<x).astype(int); x=np.minimum(x,c0)
    # the weighted truth at the same covariates only for weights that tell nothing: b1=1
    new=sp.AalenAdditive.fit(x,z[:,None],c=c,w=w); A._OWN_SAY=np.inf; old=sp.AalenAdditive.fit(x,z[:,None],c=c,w=w); A._OWN_SAY=.5
    dif=np.any(new._B_cov!=old._B_cov,axis=(1,2)); asi[0]+=dif.any(); frac.append(dif.mean()); T+=1
    for nm,k in(("med",len(new.x)//2),("last",-1)):
        t=new.x[k]; true=t if kind!="tell" else None
        if kind=="tell": continue
        for j,m in enumerate((old,new)): H[nm][j]+=abs(m.B[k][1]-true)<1.959964*np.sqrt(m._B_cov[k][1,1])
    if kind!="tell":
        k=np.searchsorted(new.x,.6,side="right")-1; D.append(new.B[k][1]-.6); Va.append(old._B_cov[k][1,1]); Vb.append(new._B_cov[k][1,1])
print(kind,N,"held: residuals alone, now",{a:[round(v/T,3) for v in b] for a,b in H.items()},"set aside in",asi[0]/T,"share of the times from it",round(np.mean(frac),3),"at 0.6: true var %.4f, mean residuals %.4f, mean now %.4f"%(np.mean(np.square(D)),np.mean(Va),np.mean(Vb)) if D else "")
