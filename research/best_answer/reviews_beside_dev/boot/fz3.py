"""Bootstraps worked out together beside one fit after another: small, tied, extreme samples."""
import numpy as np,copy,sys,warnings,surpyval as sp,collections
from surpyval.univariate.parametric import _bootstrap as B
part,of=int(sys.argv[1]),int(sys.argv[2]); real=B._solved_together; C=collections.Counter()
def heard(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: o=f()
        except Exception as e: o=type(e).__name__+str(e)
    return o,[(q.category.__name__,str(q.message)) for q in w]
for s in range(480):
    if s%of!=part: continue
    r=np.random.default_rng([9820,s]); law=("Weibull","Gumbel","GumbelLEV","Gompertz")[s%4]; n=int(r.choice([2,3,4,5,8,15,40])); kind=s//4%7
    x=10*r.weibull(1.5,n)+.05
    if kind==1: x=np.round(x)+1
    if kind==2: x=1e6*(1+1e-9*x)
    if kind==3: x=np.exp(20*r.normal(size=n))
    if kind==4: x=np.r_[np.full(n-1,3.),7.]
    if kind==5: x=x*10.**r.integers(-250,250)
    c=(r.random(n)<r.choice([0,.3,.8])).astype(int); c[0]=0
    if kind==6: x=np.where(c==1,x+50,np.round(x)+1); 
    cnt=r.integers(1,5,n) if s%2 else None
    if law[:3]=="Gum" and kind in(0,1,4,6): x=np.log(x)
    if law=="GumbelLEV": x,c=-x,-c
    tl=None
    if law in('Weibull','Gompertz') and s//28%3: tl=x*r.choice([.1,.6,.95]) if s//28%3==1 else np.where(r.random(n)<.5,0.,x*r.random(n)*.9)
    kw={} if tl is None else {'tl':tl}
    m,_=heard(lambda:getattr(sp,law).fit(x,c=c,n=cnt,**kw))
    if isinstance(m,str): C["no fit"]+=1; continue
    res=[]
    for way in (real,lambda *_:None):
        B._solved_together=way; mm=copy.deepcopy(m); g=np.random.default_rng(4)
        res.append([heard(lambda:mm.bootstrap(40,random_state=g)),float(g.random()),heard(lambda:mm.cb([float(np.median(x))],method="bca",n_boot=40,random_state=3)),heard(lambda:mm.cb([.9*float(np.max(x))],on="hf",method="bootstrap",n_boot=40,random_state=3)),0])
    a,b=res; ok=[]
    A,Bb=a[0][0],b[0][0]
    if isinstance(A,str) or isinstance(Bb,str): ok.append(A==Bb if isinstance(A,str) and isinstance(Bb,str) else False)
    else:
        ok.append(A.params.shape==Bb.params.shape and np.allclose(A.params,Bb.params,rtol=1e-7,atol=0)); ok.append((A.failed,A.no_estimate,A.no_maximum,A.unverified)==(Bb.failed,Bb.no_estimate,Bb.no_maximum,Bb.unverified))
    ok.append(a[0][1]==b[0][1]); ok.append(a[1]==b[1])
    for i in (2,3):
        p,q=a[i][0],b[i][0]; ok.append(p==q if isinstance(p,str) or isinstance(q,str) else np.allclose(p,q,rtol=1e-6,atol=0,equal_nan=True)); ok.append(a[i][1]==b[i][1])
    C["same" if all(ok) else ("DIFFERS" if not all(ok[:4]+ok[5:]) else "bca only")]+=1; C["direct"]+=getattr(m,"optimizer",None)=="direct"
    if not all(ok): print("DIFF" if not all(ok[:4]+ok[5:]) else "bca",s,law,n,kind,tl is not None,ok,"" if isinstance(A,str) or isinstance(Bb,str) else (len(A),len(Bb),A.no_estimate,Bb.no_estimate,A.unverified,Bb.unverified, np.max(np.abs(A.params/Bb.params-1)) if A.params.shape==Bb.params.shape and A.params.size else ""),[t[1][:120] for t in a[0][1]][:1],[t[1][:120] for t in b[0][1]][:1],flush=True)
print(part,dict(C))
