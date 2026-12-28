"""Likelihood-ratio bounds of renewal, degradation and joint models, a line each: run.py WHAT PART OF"""
import sys,time,json,warnings,numpy as np,surpyval as sp
WHAT,P,Q=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); K=0
def say(key,f,**extra):
    t=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=np.asarray(f(),float).ravel().tolist()
        except Exception as e: v=type(e).__name__+str(e)[:120]
    print(json.dumps(dict(key=key,v=v,t=round(time.time()-t,2),w=sorted({str(q.message)[:120] for q in W}),**extra)),flush=True)
def quiet(f):
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); return f()
if WHAT=="ren":
    from surpyval.recurrent import GeneralizedRenewal,GeneralizedOneRenewal,ARA
    for j in range(P,60,Q):
        r=np.random.default_rng([281228,90,j]); u=int(r.integers(1,5)); n=int(r.integers(4,9)); q=float(r.choice([0,.3,1,5])); x=[];i=[];c=[]
        for a in range(u):
            v=0.;t=0.
            for _ in range(n): w=8*(((v/8)**1.6-np.log(r.uniform()))**(1/1.6))-v; t+=w; v+=q*w; x.append(t); i.append(a); c.append(0)
            if j%3==0: x.append(t+float(r.uniform(1,6))); i.append(a); c.append(1)
        kw={}; D=[GeneralizedRenewal,GeneralizedRenewal,ARA,GeneralizedOneRenewal][j%4]
        if j%4==1: kw["kijima"]="ii"
        if j%5==0: kw["tl"]=None
        kw={k:v for k,v in kw.items() if v is not None}
        try: m=quiet(lambda:D.fit(np.array(x),np.array(i),c=np.array(c),**kw))
        except Exception as e: print(json.dumps(dict(key=[j,"fit"],v=repr(e)[:90],t=0,w=[]))); continue
        for nm,a in(("next_failure_qf_cb",(.5,)),("next_failure_sf_cb",(5.,)))[j%2:j%2+1] if j%3 else (("next_failure_qf_cb",(.2,)),):
            say([j,D.name if hasattr(D,"name") else str(D),nm,j%2],lambda:getattr(m,nm)(*a,alpha_ci=(.05,.2,.01)[j%3],bound=("two-sided","upper","lower")[(j//4)%3],method="lr"),p=np.asarray(m.params,float).tolist(),mx=m.maximum)
if WHAT=="deg":
    from surpyval.degradation import DegradationAnalysis as D
    for j in range(P,80,Q):
        r=np.random.default_rng([281228,91,j]); u=int(r.choice([4,8,15])); k=int(r.choice([3,6,12])); no=float(10.**r.uniform(-3,.7)); t=np.tile(np.linspace(1,10,k)*100,u); i=np.repeat(np.arange(u),k); a=np.repeat(r.normal(10,3,u),k); b=np.repeat(np.maximum(r.normal(.3,.05,u),.05),k); path=("linear","exponential","power","quadratic")[j%4]; y=a+b*t+(2e-4*t*t if path=="quadratic" else 0)+r.normal(0,no,t.size); y=np.exp(y/150) if path=="exponential" else np.abs(y)+1 if path=="power" else y; th=float(np.quantile(y,.97)*1.5)
        if j%5==0: k2=r.uniform(size=t.size)<.8; k2[:2]=True; t,y,i=t[k2],y[k2],i[k2]
        try: m=quiet(lambda:D.fit(t,y,i,threshold=th,path=path))
        except Exception as e: print(json.dumps(dict(key=[j,path,"fit"],v=repr(e)[:90],t=0,w=[]))); continue
        for age in(900.,1500.,2500.): say([j,path,u,k,round(no,4),age],lambda:m.induced_cb(age,on=("ff","sf")[j%2],alpha_ci=(.05,.2,.01)[j%3],bound=("two-sided","two-sided","lower","upper")[(j//4)%4]))
if WHAT=="joint":
    from surpyval.tests.conformance.registry import CASE_BY_NAME as C,fitted
    J=[k for k in C if "Joint" in k]
    for z,k in enumerate(J):
        if z%Q!=P: continue
        try: m=quiet(lambda:fitted(C[k]))
        except Exception as e: print(json.dumps(dict(key=[k,"fit"],v=repr(e)[:90],t=0,w=[]))); continue
        causes="causes" in k
        for on,al,bd in((("cif",.05,"two-sided"),("cif",.2,"upper")) if causes else (("sf",.05,"two-sided"),("ff",.2,"lower"),("Hf",.01,"upper"))):
            nz=getattr(m,"n_covariates",None); 
            for Z in ([.5],[.5,.2],None):
                try: quiet(lambda:m.sf([200.],Z)); break
                except Exception: continue
            say([k,on,al,bd],lambda:m.cb([200.],Z,on=on,alpha_ci=al,bound=bd,method="lr",**(dict(mode="a") if causes else {})))
