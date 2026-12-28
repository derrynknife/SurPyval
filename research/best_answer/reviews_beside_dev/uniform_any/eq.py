"""_by_one_equation: failures and running units (and turned round) beside the slope and the search of lib.py"""
import sys,warnings; sys.path.insert(0,'ua'); import numpy as np,surpyval as sp; from lib import *; from mpmath import mp,mpf; mp.dps=40; warnings.simplefilter('ignore'); np.seterr(all='ignore')
bad=0; worst=0; k=0
for j in range(500):
    r=np.random.default_rng([281228,103,j]); m=int(r.choice([2,3,5,12,40,150],p=[.2,.2,.25,.2,.1,.05])); x=r.uniform(0,10,m)+float(r.choice([0,1e6,-3])); x=np.round(x,int(r.choice([0,2,9]))); c=(r.uniform(size=m)<r.choice([.2,.5,.9])).astype(int); c[0]=0
    u=float(r.choice([1,1e-9,1e9])); n=(r.integers(1,9,m)*np.where(c==1,int(r.choice([1,10**4,10**9])),1)) if r.uniform()<.5 else None; kw=dict(c=c); 
    if n is not None: kw['n']=n
    if r.uniform()<.4: kw['tl']=np.full(m,(x.min()-1)*u)
    try: M=sp.Uniform.fit(x*u,**kw)
    except Exception as e: k+=1; s=str(e); assert 'free parameter' in s or 'stretch' in s or 'narrower' in s or 'no maximum' in s,(j,s[:150]); continue
    first,last=min(x[c==0]),max(x[c==0]); w=np.ones(m) if n is None else n; run=(c==1)&(x>first); F=int(w[c==0].sum()); a,b=M.params/u
    sl=lambda b:sum(int(q)*(mpf(float(s))-mpf(float(first)))/(mpf(b)-mpf(float(s))) for q,s in zip(w[run],x[run]))-F
    edge=max(last,x[run].max() if run.any() else last)
    lo,hi=mpf(float(edge)),mpf(float(edge))+(mpf(float(edge-first))+1)*mpf(float(w.sum()))*2
    if run.any() and (edge>last or x[run].max()==last or sl(lo)>0):
        for _ in range(75): mid=(lo+hi)/2; lo,hi=(mid,hi) if sl(mid)>0 else (lo,mid)
    e=max(abs(float(lo)-b),abs(first-a))/(float(lo)-first); worst=max(worst,e)
    if e>1e-9*(1+abs(first)/(float(lo)-first)) or M.maximum!='verified': bad+=1; print(j,m,u,M.params/u,float(lo),e,M.maximum,M.maximum_gap)
    if m<=12 and j%3==0:   # turned round
        T=sp.Uniform.fit(-x*u,c=-c,**{q:v for q,v in kw.items() if q=='n'}); 
        if max(abs(-T.params[::-1]/u-[a,b]))>1e-9*(1+abs(b)): bad+=1; print('turned',j,T.params/u,a,b)
print('bad',bad,'worst',worst,'refused',k)
