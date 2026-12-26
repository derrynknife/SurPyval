"""Data at the edges, frailty of lives: failures at the end of each group, one failure each, all alike; both trees."""
import sys,numpy as np
from common import run; from surpyval import CoxFrailty,CoxMixedEffects,Weibull,Exponential,LogNormal; from surpyval.univariate.regression.frailty import Frailty
from surpyval.univariate.competing_risks import CompetingRisksFrailty
cases=[]; fam=["gamma","lognormal","inverse_gaussian","positive_stable"]
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([4411,s]); G=int(r.integers(2,8)); kind=["last fails","one each","alike","one alike + rest run","last two tie","all fail one time a group"][s%6]; x,c,g=[],[],[]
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
    tl=x*r.uniform(0,.9,N); c2=c.copy(); c2[(c==0)&(r.random(N)<.6)]=-1
    for f in fam:
        for w in ("units","groups"):
            cases.append((f"{s} W-{f}-late-{w} {kind}|G{G}",lambda x=x,k0=k0,f=f,tl=tl,w=w: Frailty(Weibull,family=f).fit(x,tl=tl,entry_selects=w,**k0)))
        cases.append((f"{s} W-{f}-seen {kind}|G{G}",lambda x=x,c2=c2,g=g,f=f: Frailty(Weibull,family=f).fit(x,c=c2,groups=g)))
        cases.append((f"{s} E-{f} {kind}|G{G}",lambda x=x,k0=k0,f=f: Frailty(Exponential,family=f).fit(x,**k0)))
    e=[None if q else "ab"[q2%2] for q2,q in enumerate(c)]
    for w in ("units","groups"): cases.append((f"{s} CR-late-{w} {kind}|G{G}",lambda x=x,e=e,g=g,N=N,tl=tl,w=w: CompetingRisksFrailty.fit(x,np.zeros((N,0)),e,groups=g,tl=tl,entry_selects=w)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
