# newly taken fits only (the count is skipped where a best answer is proven): is the answer the best, against a search of its own?
import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from scipy.optimize import minimize
from surpyval.univariate.parametric._other_measures import data_have_one
from surpyval.univariate.parametric._fit_inputs import too_few_distinct
from surpyval.univariate.parametric.fitters.mse import plotted_points
np.seterr(all="ignore"); warnings.simplefilter("ignore")
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); C=Counter(); bad=[]; i=0
D=["Weibull","LogNormal","LogLogistic","Normal","Logistic","Gumbel","GumbelLEV","Gamma","BirnbaumSaunders","Gompertz","InverseGaussian","Beta"]
while time.time()-t0<50:
    i+=1; k=int(rng.integers(2,7)); a=float(rng.integers(1,7)); c=rng.choice([-1,0,1,2],k,p=[.2,.4,.35,.05]); x=np.where(c==0,a,rng.integers(1,8,k)).astype(float); n=rng.integers(1,5,k)
    X=np.column_stack([x,np.where(c==2,x+1,x)]) if (c==2).any() else x
    if (c==1).all(): continue
    nm=D[i%12]; d=getattr(sp,nm); X=X/10*(1 if nm=="Beta" else rng.choice([10,1e5])); 
    for how in("MPS","MSE"):
        try:
            s=sp.SurpyvalData(X,c=c,n=n)
            if too_few_distinct(s,2,plain=True) is None: continue
            one=data_have_one(d,s,how,False,None)
        except Exception as e: C[how,"check raised",type(e).__name__]+=1; bad.append((nm,how,X.tolist(),c.tolist(),repr(e)[:100])); continue
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=d.fit(X,c=c,n=n,how=how)
            except Exception as e:
                C[how,one,"refused"]+=1
                if one: bad.append((nm,how,X.tolist(),c.tolist(),n.tolist(),repr(e)[:120]))
                continue
        f=m.maximum_check(); C[how,one,f.status,bool(w)]+=1
        if not one: bad.append(("let through unproven",nm,how,X.tolist(),c.tolist(),n.tolist(),f.status)); continue
        if how=="MSE":
            q=plotted_points(s.x,s.c,s.n,s.t); g=lambda p:float(np.sum((d.ff(q[0],*p)-q[1])**2))
        else: g=lambda p:float(d.neg_mean_D(s.x,s.c,s.n,-np.inf,np.inf,*p))
        pos=np.array([b[0] is not None and b[0]>=0 for b in d.bounds]); p0=np.asarray(m.params,float); own=g(p0)
        un=lambda t:np.where(pos,np.exp(t),t); st=np.where(pos,np.log(np.where(pos,p0,1)),p0); sc=np.where(pos,1,np.abs(p0)*.3+1e-9)
        b=min((minimize(lambda t:(lambda v:v if np.isfinite(v) else 1e300)(g(un(t))),st+sc*rng.normal(size=st.size)*h,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-14,maxiter=500)) for h in(.2,1,2)),key=lambda r:r.fun)
        if own>b.fun+1e-6: bad.append(("not best",nm,how,X.tolist(),c.tolist(),n.tolist(),own,b.fun,f.status,[str(v.message)[:60] for v in w]))
        if w: bad.append(("warns",nm,how,X.tolist(),c.tolist(),n.tolist(),f.status,str(w[0].message)[:100]))
print(i,dict(C)); print(len(bad)); [print(b) for b in sorted(bad,key=lambda b:b[0]=="warns")[:8]]
