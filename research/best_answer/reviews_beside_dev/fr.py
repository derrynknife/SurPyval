import sys,numpy as np
from common import run,frail_sample
import surpyval as sp
from surpyval import CoxFrailty,WeibullFrailty,CoxMixedEffects,Weibull,Exponential,LogNormal
from surpyval.univariate.regression.frailty import Frailty
from surpyval.univariate.competing_risks import CompetingRisksFrailty
cases=[]
fam=["gamma","lognormal","inverse_gaussian","positive_stable"]
for s in range(int(sys.argv[1])):
    r,G,g,N,Z,x,c=frail_sample(s); kw=dict(Z=Z,c=c,groups=g)
    kind=["plain","weights","late","inspected"][int(r.choice(4,p=[.6,.15,.15,.1]))]
    n=r.integers(1,4,N)
    if kind=="weights": kw["n"]=n
    b=[Weibull,Exponential,LogNormal][int(r.choice(3,p=[.6,.2,.2]))]; f=fam[int(r.choice(4,p=[.55,.15,.15,.15]))]
    k2=dict(kw)
    if kind=="late": k2.update(tl=x*r.uniform(0,.8,N),entry_selects=str(r.choice(["units","groups"])) )
    if kind=="inspected":
        c2=c.copy(); c2[(c==0)&(r.random(N)<.5)]=-1; k2["c"]=c2
    cases.append((f"{s} param {b.name} {f} {kind} G{G}",lambda x=x,k2=k2,b=b,f=f: Frailty(b,family=f).fit(x,**k2)))
    f=fam[int(r.integers(4))]; cases.append((f"{s} cox {f} G{G}",lambda x=x,kw=kw,f=f: CoxFrailty.fit(x,family=f,tie_method="efron" if f in ("gamma","lognormal") else "breslow",**kw)))
    if s%2==0:
        cases.append((f"{s} me G{G}",lambda x=x,kw=kw: CoxMixedEffects.fit(x,**kw)))
        e=[None if ci else ["a","b"][int(q)] for ci,q in zip(c,r.integers(0,2,N))]
        k3=dict(kw); k3.pop("Z"); d=[Weibull,Exponential][int(r.integers(2))]
        cases.append((f"{s} cr {d.name} G{G}",lambda x=x,Z=Z,e=e,k3=k3,d=d,N=N: CompetingRisksFrailty.fit(x,np.zeros((N,0)) if Z is None else Z,e,distribution=d,**k3)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
