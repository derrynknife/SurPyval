"""Small regressions that often have no maximum: every walk's answer, its work, and how often a line fails where the last point would do, far out."""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.univariate.regression import _baseline_profile as B,_fit_skeleton as S
out=[]; cur=[]; W=B.walk_profile; pt=B.profile_point; n=[0]
def cnt(*a): n[0]+=1; return pt(*a)
B.profile_point=cnt
def walk(fun,x,j,*a,**k):
    n[0]=0; t=time.time(); v=W(fun,x,j,*a,**k); cur.append([int(j),None if v is None else v.kind,None if v is None else list(v.running),None if v is None or v.res is None else [float(v.res.fun),np.asarray(v.res.x,float).tolist()],n[0],time.time()-t]); return v
S.walk_profile=walk
from surpyval.tests.univariate.regression.test_no_maximum import _alt,_alt_terms
K=[("PH","LogNormal"),("PO","Weibull"),("PH","Gamma"),("PH","LogLogistic"),("AFT","Gamma"),("PO","LogNormal"),("PH","Weibull"),("AH","Weibull"),("AFT","LogLogistic"),("PO","Gamma"),("AH","LogNormal"),("AH","Gamma")]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20462301,i]); kd,l=K[i%12]; m=int(r.integers(4,14)); Z=r.normal(size=(m,int(r.integers(1,3)))) if r.random()<.6 else r.integers(0,2,(m,1)).astype(float); x=np.round(5*r.weibull(r.choice([.6,1.5,5]),m)+.05,2); mode=i//12%4
    if mode==0: x=np.round(5+3*Z[:,0]+r.normal(size=m)*.05,2); x=np.maximum(x,.05)
    c=(r.random(m)<.3).astype(int); X=x; tl=None
    if mode==1: c=np.where(r.random(m)<.4,2,c); X=np.c_[x,x]; X[c==2,0]=np.floor(x[c==2]); X[c==2,1]=np.floor(x[c==2])+1
    if mode==2: tl=np.zeros(m); q=r.random(m)<.5; tl[q]=x[q]*r.uniform(.3,.95,q.sum())
    if mode==3: c=np.where(r.random(m)<.4,-1,c)
    if i%4: X,c,Z=_alt(i); Z=_alt_terms(Z); tl=None; kd,l=[('PH','LogNormal'),('PO','Weibull'),('PH','Gamma')][i%4-1]
    if (np.ravel(c)==1).all(): continue
    cur=[]; t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: f=getattr(sp,kd)(getattr(sp,l)).fit(X,Z,c=c,**({} if tl is None else {"tl":tl})); rec=[f.maximum,float(f.neg_ll()),np.asarray(f.params,float).tolist()]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:300]]
    out.append([i,l+kd,*rec,sorted(str(v.message) for v in w),time.time()-t0,cur]); json.dump(out,open(sys.argv[1],"w"))
