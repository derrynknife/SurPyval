"""Odd inputs and real data of the recurrent frailties and of pooled_rate: what a user reads."""
import warnings,time,sys,numpy as np,pandas as pd
import surpyval as sp; from surpyval.recurrent import *; from surpyval import pooled_rate, datasets
def go(name,f):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f(); nl=getattr(m,"_neg_ll",None); nl=None if nl is None or callable(nl) else round(float(nl),7)
            s=f"{getattr(m,'maximum',None)} gap={getattr(m,'maximum_gap',None)} nll={nl} theta={getattr(m,'theta',None)} params={np.round(np.ravel(np.asarray(getattr(m,'params',getattr(m,'mean',[])),float)),5).tolist()}"
        except Exception as e: s="!! "+type(e).__name__+": "+str(e)[:420]
    print(f"## {name} | {s} | {[str(q.message)[:260] for q in w]}"+(f" SLOW {time.perf_counter()-t:.1f}" if time.perf_counter()-t>2 else ""))
r=np.random.default_rng(6601)
def proc(G=6,th=.5,L=100,rate=5,strs=False,b=1.3):
    x,i,c=[],[],[]
    for g in range(G):
        u=r.gamma(1/th,th) if th else 1; n=r.poisson(rate*u); x+=[*np.sort(L*r.uniform(size=n)**(1/b)),L]; k=f"unit {g}" if strs else g; i+=[k]*(n+1); c+=[0]*n+[1]
    return x,i,c
for D in (CrowAMSAA,Duane,CoxLewis,HPP):
    for fr in ("gamma","lognormal","inverse_gaussian","positive_stable"):
        x,i,c=proc(); go(f"{D} {fr}",lambda:D.fit(x,i,c,frailty=fr))
x,i,c=proc(strs=True); go("string ids",lambda:CrowAMSAA.fit(x,i,c,frailty="gamma"))
x,i,c=proc(G=1); go("one item",lambda:CrowAMSAA.fit(x,i,c,frailty="gamma"))
go("two items one event",lambda:CrowAMSAA.fit([10,50,50],[0,0,1],[0,1,1],frailty="gamma"))
go("no events",lambda:CrowAMSAA.fit([50,50],[0,1],[1,1],frailty="gamma"))
for fr in ("gamma","lognormal","inverse_gaussian"):
    go("events at the end "+fr,lambda:CrowAMSAA.fit([50,50,60,60],[0,0,1,1],[0,1,0,1],frailty=fr))
    go("failure truncated, all at end "+fr,lambda:CrowAMSAA.fit([50,60,70],[0,1,2],[0,0,0],frailty=fr))
    go("last event ends each item "+fr,lambda:CrowAMSAA.fit([20,50,30,60,5,70],[0,0,1,1,2,2],[0]*6,frailty=fr))
    go("one item has all "+fr,lambda:CrowAMSAA.fit([5,9,20,31,44,50,50,50],[0]*6+[1,2],[0]*5+[1,1,1],frailty=fr))
    go("all late "+fr,lambda:CrowAMSAA.fit([20,25,50,30,60,45,70],[0,0,0,1,1,2,2],[0,0,1,0,1,0,1],tl=[10,10,10,12,12,20,20],frailty=fr))
    go("units of 1e9 "+fr,lambda:CrowAMSAA.fit(np.array([5,9,20,50,30,50,50])*1e9,[0,0,0,0,1,1,2],[0,0,0,1,0,1,1],frailty=fr))
    go("ties "+fr,lambda:CrowAMSAA.fit([5,5,5,50,5,50,50],[0,0,0,0,1,1,2],[0,0,0,1,0,1,1],frailty=fr))
x,i,c=proc(G=40,rate=8); go("spline",lambda:SplineNHPP(2).fit(x,i,c,frailty="gamma") if callable(SplineNHPP) else None)
z=np.array([[k%2] for k in i],float); go("PI gamma",lambda:ProportionalIntensityNHPP.fit(x,z,i,c,frailty="gamma")); go("RecurrentCox",lambda:RecurrentCoxFrailty.fit(x,z,i,c))
go("RecurrentCox lognormal",lambda:RecurrentCoxFrailty.fit(x,z,i,c,family="lognormal"))
go("RecurrentCox held 0.5",lambda:RecurrentCoxFrailty.fit(x,z,i,c,theta=.5)); go("RecurrentCox held 1e5",lambda:RecurrentCoxFrailty.fit(x,z,i,c,theta=1e5)); go("RecurrentCox held 1e9",lambda:RecurrentCoxFrailty.fit(x,z,i,c,theta=1e9))
e=[None if q else "ab"[k%2] for k,q in enumerate(c)]; go("CauseSpecificFrailty",lambda:CauseSpecificFrailty.fit(x,z,i,c,e=e))
go("nested",lambda:CrowAMSAA.fit(x,i,c,frailty="gamma",cluster={k:k//4 for k in set(i)},nested=True))
for me in ("MLE","Bayes"):
  for kind in ("rate","probability"):
    for nm,ev,ex in (("plain",[3,5,1,9,12],[20,30,15,40,60]),("all 0",[0,0,0,0],[5,5,5,5]),("one source",[3],[10]),("two",[3,5],[10,20]),("only events or none",[1,0,1,0],[1,1,1,1]),("same",[2,2,2,2],[10,10,10,10]),("huge",[3e6,5e6,1e6,9e6],[2e8,3e8,1e8,4e8]),("one has all",[50,0,0,0,0],[100,100,100,100,100]),("full",[5,5,5,0],[5,5,5,5]),("zero exposure",[3,4,0,2],[10,10,0,10])):
        go(f"pooled {me} {kind} {nm}",lambda:pooled_rate(ev,ex,kind=kind,method=me,n_boot=25,random_state=1))
for n in dir(datasets):
    if n.startswith("load"): 
        try: d=getattr(datasets,n)(); print(n,type(d).__name__,getattr(d,"shape",""),list(getattr(d,"columns",[]))[:9])
        except Exception as q: print(n,q)
