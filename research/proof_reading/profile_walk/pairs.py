"""Small regressions that often have no maximum: every walk's answer, its work, and how often a line fails where the last point would do, far out."""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.univariate.regression import _baseline_profile as B,_fit_skeleton as S
import importlib.util,inspect
def load(path,name):
    q=importlib.util.spec_from_file_location("surpyval.univariate.regression."+name,path); m=importlib.util.module_from_spec(q); q.loader.exec_module(m); return m
root=sys.argv[4]; NEW=load(root+"/pw/surpyval/univariate/regression/_baseline_profile.py","_bp_new"); OLD=load(root+"/pw0/surpyval/univariate/regression/_baseline_profile.py","_bp_old"); out=[]; cur=[]; n=[0]
for m in (NEW,OLD):
    def mk(pt):
        def cnt(*a): n[0]+=1; return pt(*a)
        return cnt
    m.profile_point=mk(m.profile_point)
J=S.judge_search; sig=inspect.signature(J)
def go(m,fun,x,j,os,fl):
    n[0]=0; t=time.time()
    with np.errstate(all="ignore"):
        try: v=m.walk_profile(fun,x,j,os,fl)
        except Exception as e: return ["raised "+type(e).__name__,None,None,n[0],0]
    return [None if v is None else v.kind,None if v is None else list(v.running),None if v is None or v.res is None else [float(v.res.fun),np.asarray(v.res.x,float).tolist()],n[0],time.time()-t]
done=[0]
def judge(*a,**k):
    b=sig.bind(*a,**k); b.apply_defaults(); g=b.arguments; v=J(*a,**k)
    if done[0]<1:
        done[0]+=1; fun,res=g["fun"],g["res"]; os=tuple(g.get("one_sided") or ()); fl=g.get("floor",1.); base=[p for p,_ in g.get("baseline") or ()]
        for p in base:
            if p not in os: continue
            for d in (0.,-6.,6.,-20.,-60.):
                x=np.array(res.x,float); x[p]=OLD.from_log(OLD.to_log(float(x[p]))+d)
                if not np.isfinite(x).all(): continue
                cur.append([int(p),d,go(OLD,fun,x,p,os,fl),go(NEW,fun,x,p,os,fl)])
    return v
S.judge_search=judge
from surpyval.tests.univariate.regression.test_no_maximum import _alt,_alt_terms
ALT=len(sys.argv)>5
K=[("PH","LogNormal"),("PO","Weibull"),("PH","Gamma"),("PH","LogLogistic"),("AFT","Gamma"),("PO","LogNormal"),("PH","Weibull"),("AH","Weibull"),("AFT","LogLogistic"),("PO","Gamma"),("AH","LogNormal"),("AH","Gamma")]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20462301,i]); kd,l=K[i%12]; m=int(r.integers(4,14)); Z=r.normal(size=(m,int(r.integers(1,3)))) if r.random()<.6 else r.integers(0,2,(m,1)).astype(float); x=np.round(5*r.weibull(r.choice([.6,1.5,5]),m)+.05,2); mode=i//12%4
    if mode==0: x=np.round(5+3*Z[:,0]+r.normal(size=m)*.05,2); x=np.maximum(x,.05)
    c=(r.random(m)<.3).astype(int); X=x; tl=None
    if mode==1: c=np.where(r.random(m)<.4,2,c); X=np.c_[x,x]; X[c==2,0]=np.floor(x[c==2]); X[c==2,1]=np.floor(x[c==2])+1
    if mode==2: tl=np.zeros(m); q=r.random(m)<.5; tl[q]=x[q]*r.uniform(.3,.95,q.sum())
    if mode==3: c=np.where(r.random(m)<.4,-1,c)
    if ALT: X,c,Z=_alt(i); Z=_alt_terms(Z); tl=None; kd,l=[('PH','LogNormal'),('PO','Weibull'),('PH','Weibull'),('PO','LogNormal'),('PH','Gamma')][i%5]
    if (np.ravel(c)==1).all(): continue
    cur.clear(); done[0]=0; t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: f=getattr(sp,kd)(getattr(sp,l)).fit(X,Z,c=c,**({} if tl is None else {"tl":tl})); rec=[f.maximum,float(f.neg_ll()),np.asarray(f.params,float).tolist()]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:300]]
    out.append([i,l+kd,*rec,sorted(str(v.message) for v in w),time.time()-t0,json.loads(json.dumps(cur))]); json.dump(out,open(sys.argv[1],'w'))
