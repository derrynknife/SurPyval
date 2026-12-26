"""Data at the edges, frailty of lives: failures at the end of each group, one failure each, all alike; both trees."""
import sys,numpy as np
from common import run; from surpyval import CoxFrailty,CoxMixedEffects,Weibull,Exponential,LogNormal; from surpyval.univariate.regression.frailty import Frailty
from surpyval.univariate.competing_risks import CompetingRisksFrailty
cases=[]; fam=["gamma","lognormal","inverse_gaussian","positive_stable"]
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([4409,s]); G=int(r.integers(2,8)); kind=["last fails","one each","alike","one alike + rest run","last two tie","all fail one time a group"][s%6]; x,c,g=[],[],[]
    for k in range(G):
        L=float(np.round(r.uniform(5,50),1)); m=int(r.integers(1,5))
        if kind=="last fails": t=[L]*(m+1); d=[0]+[1]*m
        elif kind=="one each": t=[L]; d=[int(r.random()<.2)]
        elif kind=="alike": t=[20.,20.,30.]; d=[0,1,1]
        elif kind=="one alike + rest run": t=[20.+k,40.,40.]; d=[0,1,1]
        elif kind=="last two tie": t=[L*.5,L,L]; d=[1,0,0] if k%2 else [1,0,1]
        else: t=[L]*(m+1); d=[0]*(m+1) if k==0 else [0]+[1]*m
        x+=t; c+=d; g+=[k]*len(t)
    x,c,g=map(np.array,(x,c,g)); N=len(x); k0=dict(c=c,groups=g); Z=r.normal(size=(N,1))
    for f in fam:
        cases.append((f"{s} W-{f} {kind}|G{G}",lambda x=x,k0=k0,f=f: Frailty(Weibull,family=f).fit(x,**k0)))
        cases.append((f"{s} Cox-{f} {kind}|G{G}",lambda x=x,k0=k0,f=f,Z=Z: CoxFrailty.fit(x,Z=Z,family=f,tie_method="breslow",**k0)))
    cases.append((f"{s} W-gamma-Z {kind}|G{G}",lambda x=x,k0=k0,Z=Z: Frailty(Weibull).fit(x,Z=Z,**k0)))
    cases.append((f"{s} LN-gamma {kind}|G{G}",lambda x=x,k0=k0: Frailty(LogNormal).fit(x,**k0)))
    cases.append((f"{s} E-gamma {kind}|G{G}",lambda x=x,k0=k0: Frailty(Exponential).fit(x,**k0)))
    e=[None if q else "ab"[j%2] for j,q in enumerate(c)]
    cases.append((f"{s} CR {kind}|G{G}",lambda x=x,e=e,g=g,N=N: CompetingRisksFrailty.fit(x,np.zeros((N,0)),e,groups=g)))
    cases.append((f"{s} ME {kind}|G{G}",lambda x=x,k0=k0,Z=Z: CoxMixedEffects.fit(x,Z=Z,**k0)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
