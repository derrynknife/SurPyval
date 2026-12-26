import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from own import PH,exact; from gen import make
seed=int(sys.argv[1]); late=bool(seed%2); K=1 if seed<3 else 2
rng=np.random.default_rng(seed); t0=time.time(); C=Counter(); bad=[]; lo=0
while time.time()-t0<50:
    q=int(rng.integers(1,3)); xl,xr,c,tl,Z,n,e=make(rng,late,K,q)
    X=np.column_stack([xl,xr]); kw={}
    if late: kw["tl"]=tl
    if K>1: kw["e"]=np.where(e<0,None,np.array(["a","b"])[np.maximum(e,0)]).astype(object); 
    F=sp.CoxPH if K>1 or rng.random()<.4 else sp.IntervalCoxPH
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=F.fit(X,Z,c=c,n=n,**kw)
        except Exception as ex: C["exc "+type(ex).__name__+str(ex)[:40]]+=1; continue
    mx=m.maximum;  C[F.__class__.__name__,mx,bool(w)]+=1
    if type(m).__name__ not in("CoxNPMLEModel","IntervalCoxPHModel"): C["partial"]+=1; continue
    if mx in("no finite maximum",): continue
    if K>1 and np.size(m.betas)!=K*q: C['shape']+=1; continue
    o=PH(xl,xr,c,tl,e,n,Z,K); b0=np.nan_to_num(np.ravel(m.beta if K==1 else m.betas)); v,p=o.best(rng,4,b0)
    gap=m.maximum_gap
    d=v-m.log_likelihood
    if mx=="verified":
        C['aliased']+=np.isnan(np.ravel(m.beta if K==1 else m.betas)).any()
        if d>gap: C["to 50 digits"]+=1; d=float(exact(o,p))-m.log_likelihood
        if d>gap+1e-11*(1+abs(v)): bad.append(("BEATEN",F.__class__.__name__,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),e.tolist(),n.tolist(),Z.tolist(),float(d),gap,b0.tolist(),p[:K*q].tolist()))
        C["verified, own search equal"]+=abs(d)<1e-5*(1+abs(v)); 
    elif d>1e-4: lo+=1
print(seed,{str(a):int(b) for a,b in C.items()},"not verified & lower",lo,"bad",len(bad)); [print(str(b)[:700]) for b in bad[:3]]
