"""Failures only, in windows that are the same or apart: where at_a_limit takes a peak for a limit"""
import numpy as np,surpyval as sp,warnings,time,json,sys
from surpyval.univariate.competing_risks import ParametricCompetingRisks as P
from surpyval.univariate.competing_risks import _alone
warnings.simplefilter('ignore'); np.seterr(all='ignore'); T=time.time(); C={}
old=_alone.at_a_limit
import surpyval.univariate.competing_risks.parametric.parametric_competing_risks as Q
for s in range(100000):
    if time.time()-T>200: break
    r=np.random.default_rng([91,s]); kind=['known','some unknown','late'][s%3]; ends=np.sort(r.choice(np.arange(1,12),3,replace=False)).astype(float); w=[(ends[0],ends[1]),(ends[1],ends[2]),(ends[2],ends[2]+2)]
    n=int(r.integers(4,9)); k=r.integers(0,3,n); e=[str(r.choice(['a','b'],p=[.75,.25])) for _ in range(n)]
    if 'b' not in e: e[0]='b'
    if 'a' not in e: e[1]='a'
    if kind=='some unknown':
        for i in range(2,n):
            if r.random()<.5: e[i]=None
    x=[list(w[i]) for i in k]; kw={}
    if kind=='late': kw['tl']=np.array([w[i][0]*r.choice([0,.5,.9]) for i in k])
    out=[]
    for on in (True,False):
        Q.at_a_limit=old if on else (lambda *a:False)
        try: m=P.fit(x,e,c=[2]*n,dist=sp.Weibull,**kw); out.append((m.maximum,float(m.neg_ll()),np.ravel(m.params).round(3).tolist()))
        except Exception as q: out.append((type(q).__name__,str(q)[:60]))
    d=out[0][0]!=out[1][0]; C[kind,out[0][0],out[1][0]]=C.get((kind,out[0][0],out[1][0]),0)+1
    if d: print(kind,s,x,e,{a:b.tolist() for a,b in kw.items()},out,flush=True)
print(C)
