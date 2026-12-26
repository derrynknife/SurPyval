"""New samples: events at the ends of the watch, with extra events, sites, covariate, late, all laws and processes. jsonl for both trees."""
import sys,numpy as np
from common import run; from surpyval.recurrent import *
cases=[]
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([8860,s]); G=int(r.integers(2,8)); kind=["one at end","one at end, some none","several, last at end","two at end","equal watches","one early, rest at end"][s%6]; x,i,c,tl=[],[],[],[]
    for g in range(G):
        L=100. if kind=="equal watches" else float(np.round(r.uniform(20,100),1)); n=1
        if kind=="one at end": t=[L]; d=[0]
        elif kind=="one at end, some none": t=[L]; d=[0 if g==0 else int(r.random()<.5)]
        elif kind=="several, last at end": m=int(r.integers(0,4)); t=[*np.sort(np.round(L*r.random(m),1)),L]; d=[0]*(m+1)
        elif kind=="two at end": t=[L,L]; d=[0,0] if g%2==0 else [0,1]
        elif kind=="equal watches": t=[L]; d=[int(g%2)]
        else: t=[.4*L,L] if g==0 else [L]; d=[0,1] if g==0 else [0]
        x+=t; i+=[g]*len(t); c+=d; tl+=[(0. if s%4 else .1*L)]*len(t)
    kw=dict(tl=tl) if s%4==0 else {}; z=np.array([[k%2] for k in i],float)
    for D,nd in ((CrowAMSAA,"CA"),(CoxLewis,"CL"),(Duane,"Du")):
        for f in ("gamma","lognormal","inverse_gaussian"):
            if nd=="Du" and f!="gamma": continue
            cases.append((f"{s} {nd}-{f} {kind}|G{G}",lambda D=D,f=f,x=x,i=i,c=c,kw=kw: D.fit(x,i,c,frailty=f,**kw)))
    cases.append((f"{s} PI-gamma {kind}|G{G}",lambda x=x,z=z,i=i,c=c,kw=kw: ProportionalIntensityNHPP.fit(x,z,i,c,baseline=CrowAMSAA,frailty="gamma",**kw)))
    cases.append((f"{s} Cox {kind}|G{G}",lambda x=x,z=z,i=i,c=c,kw=kw: RecurrentCoxFrailty.fit(x,z,i=i,c=c,**kw)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
