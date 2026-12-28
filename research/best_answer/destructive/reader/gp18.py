"""Gamma processes with readings that did not move, on a line, or neither: plain, as a refit, bootstrap.  FIRST LAST OUT"""
import sys,json,time,warnings,numpy as np; from surpyval.degradation import GammaProcess as G
from surpyval.utils.no_maximum import fit_anyway,estimates_only
from contextlib import nullcontext
np.seterr(all="ignore"); out=open(sys.argv[3],"w")
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,77]); u=int(r.integers(1,5)); X=[];Y=[];I=[]; kind=s%4; sc=float(r.choice([1,1,100,1e4,.01]))
    for j in range(u):
        t=np.cumsum(r.choice([1.,2,3,5.5],int(r.integers(2,6))))*sc; rate=.7/sc
        if kind==0: inc=rate*np.diff(t)
        elif kind==1: inc=rate*np.diff(t)*(r.random(len(t)-1)<.6)
        elif kind==2: inc=np.round(r.gamma(np.diff(t)/sc*2,.3),2)*(r.random(len(t)-1)<.8)
        else: inc=np.round(r.gamma(np.diff(t)/sc*2,.3),1); inc=inc if r.random()<.6 else inc*0
        X+=t.tolist(); Y+=(1+np.r_[0,np.cumsum(inc)]).tolist(); I+=[j]*len(t)
    o=[]
    for nm,cm in (("plain",nullcontext),("anyway",fit_anyway),("est",estimates_only)):
        t0=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                with cm(): m=G.fit(X,Y,I,30.); o.append([nm,m.maximum,m.alpha,m.beta,-float(m.neg_ll()),np.ravel(m.qf([.1,.5,.9])).tolist(),[str(q.message)[:120] for q in w],round(time.time()-t0,3)])
            except Exception as e: o.append([nm,type(e).__name__,str(e)[:160]])
    if s%8==2 or s%8==3:
        t0=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: o.append(["boot",np.ravel(G.fit(X,Y,I,30.).cb([10.*sc,40.*sc],method="bootstrap",n_boot=30,random_state=1)).tolist(),[str(q.message)[:200] for q in w],round(time.time()-t0,2)])
            except Exception as e: o.append(["boot",type(e).__name__,str(e)[:160]])
    print(json.dumps([s,kind,sc,o]),file=out,flush=True)
