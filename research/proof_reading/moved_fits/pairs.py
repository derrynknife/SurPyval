"""Paired fits of dev and a branch. Seeds fixed. usage: cmp.py part out"""
import sys, json, time, warnings, numpy as np, surpyval as sp
part=int(sys.argv[1]); out=[]
def life(name,law):
    try: return sp.AcceleratedLife(law,getattr(sp,name))
    except Exception: return None
from surpyval.univariate.regression import *
import surpyval.univariate.regression as reg
OWN=sp.CustomDistribution("Weibull",lambda x,a,b:(x/a)**b,["alpha","beta"],((0,None),(0,None)),(0,np.inf))
M={}
for n in ("WeibullAH","GumbelAH","NormalAH","LogNormalAH","GammaAH","ExponentialAH","LogisticAH","WeibullPH","WeibullAFT","LogNormalAFT","WeibullPO"): M[n]=getattr(sp,n)
M["GompertzAH"]=sp.AH(sp.Gompertz)
for n in ("Weibull","LogNormal","Normal","Gumbel","LogLogistic"): M[n+"Dist"]=getattr(sp,n+"Distributional",None)
from surpyval.univariate.regression.accelerated_life import AcceleratedLife, Linear, Power
for a in ("Weibull","LogNormal","Exponential","Logistic","Normal"): M[a+"Linear"]=AcceleratedLife(getattr(sp,a),Linear)
M["ownLinear"]=AcceleratedLife(OWN,Linear); M["WeibullPower"]=AcceleratedLife(sp.Weibull,Power)
for n,f in (("ownAH",lambda:sp.AH(OWN)),("ownPH",lambda:sp.PH(OWN)),("ownAFT",lambda:sp.AFT(OWN))):
    try: M[n]=f()
    except Exception: pass
ONE={n:getattr(sp,n) for n in ("Weibull","LogNormal","Exponential","Gamma","Normal","Uniform")}; ONE["own"]=OWN
def kinds(r,s):
    n=int(r.integers(8,30)); Z=(np.arange(n)%2)[:,None]*1. if s%2 else r.normal(size=(n,1)); x=np.round(5*r.weibull(1.5,n)+.05,3); c=(r.random(n)<.2).astype(int); c[0]=0
    yield "ordinary",x,c,Z,{}
    yield "all alike",np.full(n,3.),np.zeros(n,int),np.zeros((n,1))+1,{}
    yield "one Z",x,c,np.ones((n,1)),{}
    T=np.median(x); yield "failures at the end of the watch",np.full(n,T),np.r_[0,0,np.ones(n-2,int)],Z,{}
    yield "ends together",np.minimum(x,T),(x>T).astype(int)*0,Z,{}
    d=np.ones(n,int); d[int(r.integers(n))]=0; yield "one failure",x,d,Z,{}
    yield "1e-6",x*1e-6,c,Z,{}; yield "1e6",x*1e6,c,Z,{}
    yield "held",x,c,Z,{"held":1}
    e=c.copy(); e[1]=-1; yield "found failed",x,e,Z,{}
    yield "late entry",x,c,Z,{"tl":x*.4*(np.arange(n)%3==0)}
    yield "weights",x,c,Z,{"w":r.uniform(.2,3,n)}
def go(name,kind,s,f,args,k):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f.fit(*args,**k); r=[m.maximum,float(m.neg_ll()),np.ravel(m.params).astype(float).tolist(),getattr(m,"maximum_gap",None)]
        except Exception as e: r=[type(e).__name__,None,str(e)[:140],None]
    out.append([name,kind,s,*r,sorted(str(q.message)[:90] for q in w),round(time.perf_counter()-t,3)])
names=[n for n in M if M[n] is not None]
if part==0 and len(sys.argv)>3: print(names)
end=time.time()+float(sys.argv[4]) if len(sys.argv)>4 else 1e18
for s in range(int(sys.argv[3]) if len(sys.argv)>3 else 2):
  for i,(kind,x,c,Z,k) in enumerate(kinds(np.random.default_rng([2026,part,s]),s)):
    for n in names:
        if time.time()>end: break
        q=dict(k); f=M[n]
        if q.pop("held",0): 
            q["fixed"]={}
            pm=list(getattr(f,"param_map",None) or getattr(getattr(f,"dist",None),"param_map",{})); 
            if not pm: continue
            q["fixed"]={pm[-1]:2.0}
        go(n,kind,[part,s],f,(x,Z if 'Linear' not in n and 'Power' not in n else np.round(np.abs(Z)*2)+1),dict(c=c,**q))
    for n,f in ONE.items():
        q=dict(k); 
        if q.pop("held",0): q["fixed"]={list(f.param_map)[-1]:2.0}
        go(n,kind,[part,s],f,(x,),dict(c=c,**q)); 
        if n not in("Uniform","own") : go(n+" lfp",kind,[part,s],f,(x,),dict(c=c,lfp=True,**q))
json.dump(out,open(sys.argv[2],"w"))
