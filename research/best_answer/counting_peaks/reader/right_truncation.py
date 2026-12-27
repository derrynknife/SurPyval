"""Theorem 17 and Corollaries 6, 7 of truncated_regressions.rst: the curve p(b) and G by my own numbers beside
WeibullPH.fit / Weibull.fit. Seeds 97000 + s, fixed before the first run."""
import numpy as np,warnings,collections,sys
from scipy.optimize import minimize_scalar
import surpyval as sp
INF=np.inf
def g(w): return np.log(-np.expm1(-w))
def row(w,th,b):   # density in the log age; ages scaled by 10
    q,s,e,l,r,n=w; H=lambda a,c:(c**b-a**b if a>0 else c**b)/b
    if th==0:
        W=H(l,r) if r<INF else INF
        if q==0: return -INF if r==INF else n*(b*np.log(s)-np.log(W))
        if q==1: return 0. if r==INF else n*np.log(H(s,r)/W)
        return -INF if r==INF else n*np.log(H(s,e)/W)
    v=-th*H(l,s) if s>l else 0.
    if q==0: v+=np.log(th)+b*np.log(s)
    elif q==1: v+=0 if r==INF else g(th*H(s,r))
    else: v+=g(th*H(s,e))
    if r<INF: v-=g(th*H(l,r))
    return n*v
def best(R,b):
    f=lambda u:-sum(row(w,np.exp(u),b) for w in R)
    c=np.log(b)-b*np.log(max(w[2] if w[2]<INF else w[1] for w in R)); G=np.linspace(c-14,c+14+3*b,140)
    y=np.array([f(u) for u in G]);y[~np.isfinite(y)]=1e300;j=y.argmin()
    o=minimize_scalar(f,bounds=(G[max(j-1,0)],G[min(j+1,139)]),method='bounded',options=dict(xatol=1e-10))
    z=sum(row(w,0.,b) for w in R); return max(-o.fun,z)
def Gg(R,b):
    t=0.
    for q,s,e,l,r,n in R:
        if r==INF: t-=n*(s**b-l**b if l>0 else s**b); continue
        ee=r if q==1 else e; t+=n*((r**b+(l**b if l>0 else 0))/2-(ee**b+(s**b if s>0 else 0))/2)
    return t
def sample(s,K):
    r=np.random.default_rng(97000+s);out=[]
    for k in range(K):
        R=[]
        for _ in range(int(r.integers(2,6))):
            q=int(r.choice([0,0,0,1,2,-1])); u=float(r.integers(3,10)); e=u+float(r.integers(1,4)); l=float(r.choice([0,0,1,2]))
            end=r.random()<.8; top=(u if q in(0,-1) else e)+float(r.choice([0,1,2,5])) if end else INF
            if q==1: top=u+float(r.choice([1,3,6])) if end else INF
            w=(q,l if q==-1 else u, u if q in(0,-1) else (INF if q==1 else e),l,top,int(r.integers(1,4)))
            if q==1: w=(1,u,top,l,top,w[5])
            if q==-1 and top==u: continue
            R.append(w)
        out.append(R)
    out[0].append((0,float(r.integers(3,10)),0.,0.,0.,1)); w=out[0][-1]; out[0][-1]=(0,w[1],w[1],0.,w[1]+float(r.choice([0,1,3])),1)
    return out
T=collections.Counter();odd=[]
for s in range(260):
    K=1+s%2; D=sample(s,K)
    if any(not any(w[1]>w[3] for w in R) for R in D): continue
    D=[[tuple(v/10 if i in(1,2,3,4) else v for i,v in enumerate(w)) for w in R] for R in D]
    rule=all(max(w[1] for w in R if w[1]>w[3])<=min([w[2] for w in R if w[0]!=1 and w[2]<w[4]]+[INF]) for R in D)
    X=[];c=[];n=[];tl=[];tr=[];Z=[]
    for k,R in enumerate(D):
        for q,a,e,l,r,m in R:
            X.append([a,e] if q==2 else [e,e] if q==-1 else [a,a]);c.append(q);n.append(m);tl.append(l);tr.append(r);Z.append([float(k)])
    kw=dict(x=X,c=c,n=n,tl=tl,tr=tr)
    if rule: want='rule'
    else:
        B=np.geomspace(.03,150,90)
        with np.errstate(all='ignore'): p=[sum(best(R,b) for R in D) for b in B]
        p=np.where(np.isfinite(p),p,-1e300); j=int(np.argmax(p))
        with np.errstate(all='ignore'): o=minimize_scalar(lambda u:-sum(best(R,np.exp(u)) for R in D),bounds=(np.log(B[max(j-1,0)]),np.log(B[min(j+1,89)])),method='bounded',options=dict(xatol=1e-9))
        b=np.exp(o.x); need=[R for R in D if not any(w[4]==INF and w[0]!=1 for w in R)]
        mn=min([Gg(R,b)/sum(w[5]*max(w[1],w[2] if w[2]<INF else 0)**b for w in R) for R in need]+[1.])
        want='best' if mn>1e-6 else 'none' if mn<-1e-6 else 'edge'
    msg=[]
    with warnings.catch_warnings(record=True) as WW:
        warnings.simplefilter('always')
        try:
            M=sp.Weibull.fit(**kw) if K==1 else sp.WeibullPH.fit(Z=Z,**kw); got='fit'
            if want in('best','none'):
                v=-M.neg_ll()+sum(w[5]*np.log(w[1]) for R in D for w in R if w[0]==0)
                got+=' at the sup' if abs(v+o.fun)<1e-3 else ' LOWER' if v<-o.fun else ' HIGHER'
            if any('imum' in str(x.message) or 'converg' in str(x.message) or 'finite' in str(x.message) for x in WW): got+=', warned'
        except Exception as e: got=type(e).__name__
    T[K,want,got]+=1
    if (want=='best' and 'at the sup' not in got) or (want=='none' and 'fit' in got): odd.append((s,want,got,round(b,3),round(mn,5)))
for k,v in sorted(T.items()): print(v,k)
print(odd[:40])
