"""Does the verdict hang on the unit of time or on where the covariates are;
options; equal weights; saved models."""
import sys,json,os,numpy as np,surpyval as sp,warnings,collections; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng([20261228,2501]); C=collections.Counter(); bad=[]
def se(F,x,**k):
    try: return np.asarray(getattr(sp,F).fit(x,**k).standard_errors(),float)
    except Exception as e: return type(e).__name__
def st(s): return s if isinstance(s,str) else ("nan" if np.isnan(s).any() else "ok")
for i in range(260):
    m=int(r.choice([2,3,4,5,8,20])); x=np.round(r.weibull(2,m)*10+1,1); c=(r.random(m)<.25)*1; c[:2]=0; w=np.exp(r.normal(0,r.choice([.3,1,2]),m)); F=str(r.choice(["Weibull","LogNormal","Gamma","WeibullPH","WeibullAFT","LogNormalAFT","ExponentialPH"]))
    k={}; reg=F[-2:] in("PH","FT")
    if reg: k["Z"]=r.choice([0.,1.],(m,1)) if r.random()<.5 else r.normal(size=(m,1))
    v=[se(F,x*u,c=c,w=w,**k) for u in(1,1e-6,1e6)]
    if reg: v+=[se(F,x,c=c,w=w,Z=k["Z"]+d) for d in(5,100,1e4)]
    v.append(se(F,x,c=c,w=w*1e5,**k)); s=[st(q) for q in v]; C[(reg,"same" if len(set(s))==1 else "DIFFERS")]+=1
    s2=[q for q in s if q!="BaselineAtOriginError"]
    if len(set(s2))>1: bad.append((i,F,m,s))
print(dict(C)); [print(b) for b in bad[:25]]
def go(l,f):
    try: print(l,np.round(np.asarray(f(),float),4).tolist())
    except Exception as e: print(l,type(e).__name__,str(e)[:330])
x=[10.,20,31]; W=[1.,2,1.5]
go("offset 3",lambda:sp.Weibull.fit([10.,11,13,18],offset=True,w=[1.,2,1,1]).standard_errors()); go("offset 6",lambda:sp.Weibull.fit([10.,11,13,18,25,29,40],offset=True,w=[1.,2,1,1,1,2,1]).standard_errors())
go("offset 3 units",lambda:sp.LogNormal.fit([10.,12,19,19],offset=True,w=[1.,2,1,1]).standard_errors())
go("c=-1",lambda:sp.Weibull.fit(x,c=[0,0,-1],w=W).standard_errors()); go("tie in value, two kinds",lambda:sp.Weibull.fit([10.,20,20],c=[0,0,1],w=W).standard_errors()); go("two and a found failed",lambda:sp.Weibull.fit([10.,20],c=[0,-1],w=W[:2]).standard_errors())
go("lfp",lambda:sp.Weibull.fit([1.,2,3,30],c=[0,0,0,1],w=[1,2,1,1.],n=[1,1,1,5],lfp=True).standard_errors()); go("lfp 3",lambda:sp.Weibull.fit([1.,2,30],c=[0,0,1],w=[1,2,1.],n=[1,1,5],lfp=True).standard_errors())
go("equal weights 3",lambda:sp.Weibull.fit(x,w=[2.]*3).covariance()); go("no weights 2",lambda:sp.Weibull.fit(x[:2]).covariance()); go("no w reg",lambda:sp.WeibullPH.fit(x,[[0.],[1],[0]]).standard_errors())
go("window from 0",lambda:sp.Weibull.fit([10.,20,20],tl=[-np.inf,-np.inf,0],w=W).standard_errors())
f=sys.argv[1]
if "u0" in sp.__file__: json.dump([sp.Weibull.fit(x[:2],w=W[:2]).to_dict(),sp.LogNormal.fit(x[:2],w=W[:2]).to_dict(),sp.Weibull.fit(x,w=W).to_dict(),sp.WeibullPH.fit(x+[25.,14],[[0.],[1],[0],[1],[1]],w=W+[1,1]).to_dict()],open(f,"w"))
for j,d in enumerate(json.load(open(f))):
    go(f"old saved {j}",lambda:sp.from_dict(d).covariance())
