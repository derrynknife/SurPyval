"""param_cb(method='lr') of the repair models: run.py OUT PART OF N"""
import sys,json,time,warnings,pickle,numpy as np,surpyval as sp
from surpyval.recurrent import GeneralizedRenewal,GeneralizedOneRenewal,ARA,ARI
out,P,Q,N=open(sys.argv[1],'w'),*map(int,sys.argv[2:5])
def fit(j):
    r=np.random.default_rng([281228,104,j]); u=int(r.integers(1,7)); n=int(r.integers(3,14)); q=float(r.choice([0,.05,.4,1,3])); sh=float(r.choice([.8,1.6,3])); unit=float(r.choice([1,1,1e-5,1e5])); x=[];i=[];c=[];tl=[]; late=j%6==5
    for a in range(u):
        v=0.;t=0.; s=float(r.uniform(0,5)) if late else 0.
        for _ in range(n): w=8*(((v/8)**sh-np.log(r.uniform()))**(1/sh))-v; t+=max(w,1e-6); v+=q*w; x.append(t+s); i.append(a); c.append(0); tl.append(s)
        if j%2==0: x.append(t+s+float(r.uniform(1,6))); i.append(a); c.append(1); tl.append(s)
    kw={}; k=j%6; D=[GeneralizedRenewal,GeneralizedRenewal,ARA,GeneralizedOneRenewal,ARI,GeneralizedRenewal][k]; d=[sp.Weibull,sp.LogNormal,sp.Gamma,sp.Weibull][(j//6)%4]
    if k in(1,): kw["kijima"]="ii"
    if k in(0,1,3,5): kw["dist"]=d
    if k==2 and j%4==0: kw["m"]=2
    x=np.array(x)
    if j%7==6: x=np.round(x,1)
    if late: kw["tl"]=np.array(tl)*unit
    return D,lambda:D.fit(x*unit,np.array(i),c=np.array(c),**kw),dict(j=j,D=type(D).__name__,q=q,u=u,n=n,unit=unit,kw={a:str(getattr(b,'name',b))[:12] for a,b in kw.items() if a!='tl'},late=late)
for j in range(P,N,Q):
    D,f,R=fit(j)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: M=f()
        except Exception as e: R["fit"]=repr(e)[:120]; print(json.dumps(R),file=out,flush=True); continue
        R["p"]=np.asarray(M._mle_values() if hasattr(M,'_mle_values') else M.params,float).tolist(); R["mx"]=M.maximum; al=[.05,.2,.01][j%3]; bd=["two-sided","two-sided","lower","upper"][(j//5)%4]; v={};T={}
        if j%9==0: M=pickle.loads(pickle.dumps(M))
        for k in M.parameter_names:
            t=time.process_time()
            try: v[k]=np.asarray(M.param_cb(k,alpha_ci=al,bound=bd,method="lr"),float).ravel().tolist()
            except Exception as e: v[k]=repr(e)[:120]
            T[k]=round(time.process_time()-t,2)
        R["v"]=v;R["t"]=T;R["bd"]=bd
    R["w"]=[str(q.message)[:260] for q in W]; print(json.dumps(R),file=out,flush=True)
