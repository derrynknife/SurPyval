import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.nonparametric.plotting_positions import plotting_positions as pp
inf=np.inf; T=[3.5,5.5,8.,8.5]
# (c) the page's numbers
X=[[3.,3],[5,5],[8,8],[9,9],[4,7]]; c=[0,0,0,0,2]
for k in(0,300):
    x=X+([[0.,inf]] if k else []); n=[1]*5+([k] if k else []); cc=c+([2] if k else [])
    print("silent",k,{e[:2]+e.split("-")[-1][:2]:float(np.ravel(sp.Turnbull.fit(x=x,c=cc,n=n,turnbull_estimator=e).sf([8.]))[0]) for e in("Fleming-Harrington","Kaplan-Meier","Nelson-Aalen")})
def rnd(s,win):
    g=np.random.default_rng(s); n=10; a=g.integers(1,9,n).astype(float); b=a+g.integers(0,4,n); c=np.where(a<b,2,g.choice([0,0,1,-1],n)); 
    tl=np.where(g.random(n)<.4,np.maximum(a-g.integers(1,3,n),0),-inf) if win else np.full(n,-inf); tl=np.where((tl>=a),-inf,tl); tr=np.where(g.random(n)<.4,b+g.integers(1,4,n),inf) if win else np.full(n,inf)
    return np.column_stack([a,b]),c,g.integers(1,4,n),tl,tr
for alg in("NPMLE","EM"):
  for win in(0,1):
    for e in("Kaplan-Meier","Nelson-Aalen","Fleming-Harrington"):
        d=[];v=[];ref=0
        for s in range(60):
            x,c,n,tl,tr=rnd(s,win); 
            S=[([0.,0.],1,4,-inf,inf)]+([([2.,6.],2,3,2.,6.),([5.,5.],-1,2,1.,5.)] if win else [])
            x2=np.vstack([x]+[q[0] for q in S]); c2=np.r_[c,[q[1] for q in S]]; n2=np.r_[n,[q[2] for q in S]]; t1=np.r_[tl,[q[3] for q in S]]; t2=np.r_[tr,[q[4] for q in S]]
            try:
                kw=dict(turnbull_estimator=e); 
                if alg=="EM": kw["turnbull_algorithm"]="EM"
                a=sp.Turnbull.fit(x=x,c=c,n=n,tl=tl,tr=tr,**kw); b=sp.Turnbull.fit(x=x2,c=c2,n=n2,tl=t1,tr=t2,**kw)
                d.append(np.nanmax(np.abs(a.sf(T)-b.sf(T)))); q=np.abs(a.cb(T)-b.cb(T)); v.append(np.nanmax(q) if np.isfinite(q).any() else 0)
            except Exception as E_: ref+=1; last=repr(E_)[:100]
        print(alg,"windows" if win else "no windows",e,"estimate moves by at most",f"{max(d) if d else -1:.1e}","median",f"{np.median(d) if d else -1:.1e}","bounds",f"{max(v) if v else -1:.1e}","refused",ref,last if ref else "")
# (d)
x=[2.,3,5,5,7,8,9]; c=[0,1,0,0,1,0,0]
import inspect
from surpyval.univariate.nonparametric import plotting_positions as mod
names=[k for k in("Blom","Median","ECDF","ECDF_Adj","Modal","Midpoint","Mean","Weibull","Benard","Beard","Hazen","Gringorten","Tukey","DPW","Filliben","Exact","None","Kaplan-Meier","Nelson-Aalen","Fleming-Harrington","Larsen","Cunnane")]
for h in names:
    try:
        a=pp(x,c=c,heuristic=h); b=pp([0.,0]+x,c=[1,1]+c,heuristic=h); f=lambda r:np.asarray(r[3])[np.asarray(r[2])>0]; print(h,"same" if np.allclose(f(a),f(b)) else "moves",end="; ")
    except Exception as E_: print(h,repr(E_)[:60],end="; ")
print()
for k,(xx,cc) in {"failed by inf":([2.,3,5,inf],[0,0,1,-1]),"running at -inf":([2.,3,5,-inf],[0,0,1,1]),"running at inf":([2.,3,5,inf],[0,0,1,1])}.items():
    for nm in("Weibull","KaplanMeier"):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=getattr(sp,nm).fit(xx,c=cc); print(k,nm,getattr(m,"params",None) if nm=="Weibull" else m.sf([2.,3.]),"without",sp.Weibull.fit(xx[:3],c=cc[:3]).params if nm=="Weibull" else sp.KaplanMeier.fit(xx[:3],c=cc[:3]).sf([2.,3.]),[str(w.message)[:70] for w in W])
            except Exception as E_: print(k,nm,repr(E_)[:140])
