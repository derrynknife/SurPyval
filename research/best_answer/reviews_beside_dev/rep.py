"""Repair models, what their author had not compared."""
import sys,json,numpy as np,pickle
from more_h import grab
import surpyval as sp; from surpyval import *; from surpyval.recurrent import *
from surpyval.recurrent import Duane,CrowAMSAA,CoxLewis
f=open(sys.argv[2],"w"); part=int(sys.argv[3])
for s in range(int(sys.argv[1])):
    if s%2!=part: continue
    r=np.random.default_rng([7701,s]); items=int(r.integers(1,7)); m=int(r.choice([3,8,25])); sh=r.choice([.8,1.5,2.5]); q=r.choice([0,.3,.8,1.])
    x,i,c,z,tl=[],[],[],[],[]
    w=r.normal(size=items)
    for k in range(items):
        n=int(r.integers(2,m+2)); t=0;v=0; ts=[]
        for _ in range(n):
            e=r.exponential()*np.exp(-.4*w[k]); g=10*((v/10)**sh+e)**(1/sh)-v; t+=g; v=q*(v+g); ts.append(t)
        x+=ts; i+=[k]*n; c+=[0]*(n-1)+[int(r.random()<.6)]; z+=[[w[k]]]*n; tl+=[ts[0]*.4 if s%3==0 else 0.]*n
    x=np.round(x,2); N=len(x); lt=dict(tl=tl) if s%3==0 else {}
    M={"K1 W":lambda:GeneralizedRenewal.fit(x,i,c,**lt),"K2 W":lambda:GeneralizedRenewal.fit(x,i,c,kijima="ii",**lt),"ARA inf":lambda:ARA.fit(x,i,c,m=np.inf,**lt),"ARA 1":lambda:ARA.fit(x,i,c,**lt),
       "K1 LL":lambda:GeneralizedRenewal.fit(x,i,c,dist=LogLogistic,**lt),"K1 Gom":lambda:GeneralizedRenewal.fit(x,i,c,dist=Gompertz,**lt),"K1 Gam":lambda:GeneralizedRenewal.fit(x,i,c,dist=Gamma,**lt),"K1 Exp":lambda:GeneralizedRenewal.fit(x,i,c,dist=Exponential,**lt),
       "ARI Duane":lambda:ARI.fit(x,i,c,baseline=Duane,**lt),"ARI CoxLewis":lambda:ARI.fit(x,i,c,baseline=CoxLewis,**lt),"G1 W":lambda:GeneralizedOneRenewal.fit(x,i,c,**lt),"G1 LN":lambda:GeneralizedOneRenewal.fit(x,i,c,dist=LogNormal,**lt)}
    if items>2: M.update({"PI K1":lambda:ProportionalIntensityRenewal.fit(x,z,i,c,**lt),"PI K2":lambda:ProportionalIntensityRenewal.fit(x,z,i,c,kijima="ii",**lt),"PI ARA":lambda:ProportionalIntensityARA.fit(x,z,i,c,**lt),"PI ARI":lambda:ProportionalIntensityARI.fit(x,z,i,c,**lt),"PI G1":lambda:ProportionalIntensityG1Renewal.fit(x,z,i,c,**lt)})
    if s%5==0: M["K1 EW"]=lambda:GeneralizedRenewal.fit(x,i,c,dist=ExpoWeibull)
    for name,call in M.items():
        box={}
        def go(): box["m"]=m=call(); return [-float(m.log_likelihood)]
        R=dict(s=s,name=name,G=99,N=N,items=items,late=bool(lt),fit=grab(go)); m=box.get("m")
        if m is not None:
            R["max"]=m.maximum; R["gap"]=getattr(m,"maximum_gap",None); R["th"]=[float(getattr(m,"q",getattr(m,"rho",np.nan)) or 0)]
            R["se"]=grab(lambda:m.standard_errors()); R["wald"]=grab(lambda:m.param_cb(m.parameter_names[-1] if hasattr(m,"parameter_names") else "q"))
            R["rep"]=grab(lambda:repr(m)); 
            def back():
                q=type(m).from_dict(json.loads(json.dumps(m.to_dict()))); R["rep2"]=dict(v=repr(q),e=None,w=[],sec=0); assert q.maximum==m.maximum; pickle.loads(pickle.dumps(m)); return [0]
            R["save"]=grab(back)
        f.write(json.dumps(R)+"\n"); f.flush()
