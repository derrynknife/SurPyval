"""The sign that decides, against exact fractions, for late narrow windows; groups by one covariate."""
import numpy as np, sys, warnings
from fractions import Fraction as Q
from collections import Counter
warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.recurrent.regression._growth_limit import settled
from surpyval.recurrent.regression._separation import watched_of
from surpyval.utils.recurrent_utils import handle_xicn
T=Counter(); r=np.random.default_rng(77)
for k in range(2400):
    at=float(r.choice([0.,10.,1e3,1e6,1e8,1e10])); m=int(r.integers(2,5)); same=k%2==0; W=float(r.integers(3,9)); unit=float(r.choice([1.,1e-6,1e6]))
    X=[];I=[];C=[];TL=[];S=[]
    for u in range(m):
        a=at+(0. if same else float(r.integers(0,4))); b=at+W+(0. if same else float(r.integers(4,8))); n=int(r.integers(1,5))
        t=np.sort(a+(b-a)*(r.integers(1,20,n)/20 if k%3 else r.random(n))); t=t[(t>a)&(t<b)]
        if not t.size: t=np.array([(a+b)/2])
        X+=[*(t*unit),b*unit];I+=[u]*(t.size+1);C+=[0]*t.size+[1];TL+=[a*unit]*(t.size+1); S.append((Q(a*unit),Q(b*unit),[Q(v) for v in (t*unit).tolist()],u%2))
    X=np.array(X);TL=np.array(TL)
    try: w=watched_of(handle_xicn(X,i=np.array(I),c=np.array(C),tl=TL,Z=(np.array(I)%2)[:,None].astype(float),as_recurrent_data=True))
    except ValueError as e: T["data refused"]+=1; continue
    for B,p,e in ((sp.GoelOkumoto,1,1),(sp.YamadaDelayedS,2,1),(sp.RayleighDefects,2,2)):
        slope=Q(0)
        for z in (0,1):
            own=[s for s in S if s[3]==z]
            if not own: continue
            ts=[t for s in own for t in s[2]]; span=sum((b**p-a**p)/p for a,b,_,_ in own); mom=sum((b**(p+e)-a**(p+e))/(p+e) for a,b,_,_ in own)
            slope+=len(ts)*mom/span-sum(t**e for t in ts)
        says=settled(B,w); right="best" if slope>0 else "limit" if slope<0 else "tie"
        T[(at,"right" if says==right else "left open" if says is None else "WRONG")]+=1
        if says not in (None,right): print(k,B,at,unit,float(slope),says,right)
for a,b in sorted(T.items(),key=str): print(b,a)
