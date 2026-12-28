"""Gompertz with rows of every kind in windows: its likelihood beside one in 50
digits, its slope in the counts, weighted fits beside plain ones, and time.
Seeds 0..199 fixed first."""
import sys,time,warnings,numpy as np; sys.path.append(sys.argv[1]); import mpmath as mp, surpyval as sp; warnings.simplefilter("ignore"); mp.mp.dps=50
def data(s,n=None):
    r=np.random.default_rng([808,s]); n=n or int(r.integers(4,25)); x=np.round(r.uniform(.5,20,n),2); X=np.column_stack([x,x]); c=r.choice([0,0,1,-1,2],n); X[c==2,1]+=np.round(r.uniform(.5,6,(c==2).sum()),2)
    tl=np.where(r.random(n)<.6,np.round(x*r.uniform(0,.97,n),2),-np.inf); tr=np.where(r.random(n)<.35,np.round(X[:,1]*r.uniform(1.05,2,n),2),np.inf)
    if s%5==0: tl[:]=np.maximum(tl,.1)
    return X,c,r.integers(1,5,n),tl,tr,r.uniform(.4,2.5,n)
def ll(X,c,n,tl,tr,a,b):
    a,b=mp.mpf(a),mp.mpf(b); H=lambda t: b/a*mp.expm1(a*mp.mpf(t)) if np.isfinite(t) and t>0 else (mp.inf if t>0 else mp.mpf(0)); S=lambda t: mp.exp(-H(t)); out=0
    for (lo,hi),k,m,l,u in zip(X,c,n,tl,tr):
        w=S(l)-S(u); m=mp.mpf(float(m))
        p={0:lambda: b*mp.exp(a*mp.mpf(lo))*S(lo),1:lambda: S(lo)-S(u),-1:lambda: S(l)-S(hi),2:lambda: S(lo)-S(hi)}[int(k)]()
        out+=m*mp.log(p/w)
    return out
worst=0; ww=0; bad=0
for s in range(200):
    X,c,n,tl,tr,w=data(s)
    for weights in (None,w):
        d=sp.SurpyvalData(X,c=c,n=n,tl=tl,tr=tr,**({} if weights is None else {"w":weights})); k=n if weights is None else n*weights*np.sum(n)/np.sum(n*weights)
        for a,b in ((.1,.02),(.7,.001),(-.05,.2),(1e-9,.1)):
            t=ll(X,c,k,tl,tr,a,b); g=float(sp.Gompertz._neg_ll_func(d,a,b,0.,0.,1.)); e=abs(g+float(t))/(1+abs(float(t)))
            if weights is None: worst=max(worst,e)
            else: ww=max(ww,e)
            if e>1e-7 and bad<4: bad+=1; print("off",s,weights is not None,a,b,g,-float(t),c.tolist())
print("worst plain %.1e weighted %.1e"%(worst,ww))
z=m=0; rat=[]
for s in range(60):
    X,c,n,tl,tr,w=data(s,80)
    try: p=sp.Gompertz.fit(X,c=c,tl=tl,tr=tr); q=sp.Gompertz.fit(X,c=c,tl=tl,tr=tr,w=np.full(80,2.)); a=np.diag(p.covariance()); b=np.diag(q.covariance()); rat.append(np.sqrt(b/a))
    except Exception as e: m+=1
print("same weights: robust over plain se, median and range",np.round([np.median(rat),np.min(rat),np.max(rat)],3),"no fit",m)
X,c,n,tl,tr,w=data(1,3000); t=time.time(); sp.Gompertz.fit(X,c=c,n=n,tl=tl,tr=tr); print("3,000 rows %.2f s"%(time.time()-t))
