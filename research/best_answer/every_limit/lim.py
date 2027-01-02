# smallest value's law, rows (x, l, s, e, r, n), exact: s==e. ages v; l=-inf from start
import numpy as np, itertools, sys
from scipy.optimize import linprog, minimize
inf=np.inf
def l1me(x):  # log(1-exp(-x)), x>=0
    with np.errstate(all='ignore'):
        return np.where(x>0.69, np.log1p(-np.exp(-x)), np.log(-np.expm1(-x)))
def logLam(mu,b,p,q):  # log of int_p^q e^{mu+bv}
    if p>=q: return -inf
    if q==inf: return inf
    if b==0: return -inf if False else (inf if p==-inf else mu+np.log(q-p))
    if p==-inf: return mu+b*q-np.log(b)
    return mu+b*q-np.log(b)+float(l1me(b*(q-p)))
def row(mu,b,l,s,e,r):
    A=np.exp(min(logLam(mu,b,l,s),700)); W=logLam(mu,b,l,r)
    den=float(l1me(np.exp(min(W,700)))) if r<inf and W>=-32 else 0.
    if W<-32 and r<inf: return rare(b,l,s,e,r)
    if s==e: return mu+b*s-A-den
    lm=logLam(mu,b,s,e); t=0. if e==inf else (lm if lm<-40 else float(l1me(np.exp(min(lm,700)))))
    if W<-32 and r<inf:
        return rare(b,l,s,e,r)
    return -A+t-den
def frac(b,p,q,l,r): # log share of [p,q] under density e^{bv} on [l,r]
    def g(a,c):
        if b==0: return np.log(c-a)
        return b*c+(0. if a==-inf else float(l1me(b*(c-a))))
    return g(p,q)-g(l,r)
def rare(b,l,s,e,r):  # limit mu->-inf
    if r==inf: return 0. if e==inf else -inf
    if s==e: return b*s - ((b*r-np.log(b) if l==-inf else b*r-np.log(b)+float(l1me(b*(r-l)))) if b>0 else np.log(r-l))
    return frac(b,s,e,l,r)
def ll(k,b,D):
    return sum(d[5]*row(d[0]@k,b,*d[1:5]) for d in D)
KAP={}
def signs_of(D, b0, steep=False):
    """feasible sign patterns by LP: b0 False: rare way; True: flat way. returns list of (sign vector over distinct rows)"""
    p=len(D[0][0]); out=[]
    # variables kappa; for flat: value g_i = x'kappa + 1{from start}  (kappa=-theta)
    X=np.array([d[0] for d in D]); off=np.array([1. if (b0 and d[1]==-inf) else 0. for d in D])
    key={}; 
    for i in range(len(D)): key.setdefault((tuple(X[i]),off[i]),[]).append(i)
    ks=list(key); 
    allowed=[]
    for kk in ks:
        a={-1,0,1}
        for i in key[kk]:
            _,l,s,e,r,_n=D[i]
            alive=s>l; failed=e<r or s==e
            if b0 and l==-inf and alive and (r<inf): return []
            if b0 and l==-inf and (s==e or (alive and e<inf)): return []
            if alive: a&={-1,0}
            if (e<inf) and r==inf: a&={0,1}
            if s==e and False: pass
        allowed.append(sorted(a))
    for sg in itertools.product(*allowed):
        if not b0 and all(q==0 for q in sg): continue
        # feasibility with strict margin eps max
        Au=[];bu=[];Ae=[];be=[]
        for kk,q in zip(ks,sg):
            x=np.array(kk[0]);o=kk[1]
            if q==0: Ae.append(np.r_[x,0.]);be.append(-o)
            elif q>0: Au.append(np.r_[-x,1.]);bu.append(o)
            else: Au.append(np.r_[x,1.]);bu.append(-o)
        c=np.r_[np.zeros(p),-1.]
        res=linprog(c,A_ub=Au or None,b_ub=bu or None,A_eq=Ae or None,b_eq=be or None,bounds=[(-1e3,1e3)]*p+[(0,1)])
        if res.status==0 and (res.x[-1]>1e-7 or not Au):
            sv=np.zeros(len(D),int)
            for kk,q in zip(ks,sg):
                for i in key[kk]: sv[i]=q
            out.append(sv); KAP[tuple(sv),b0]=res.x[:p]
    return out
def rule(D):
    p=len(D[0][0]);Au=[];bu=[]
    for x,l,s,e,r,n in D:
        if s>l: Au.append(-x);bu.append(-s)
        if e<r: Au.append(x);bu.append(e)
    if not Au: return True
    return linprog(np.zeros(p),A_ub=Au,b_ub=bu,bounds=[(None,None)]*p).status==0
def best(f,starts):
    o=(-inf,None)
    for s in starts:
        try:
            r=minimize(lambda t:-max(f(t),-1e8),s,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-11,maxiter=6000,maxfev=6000))
            r=minimize(lambda t:-max(f(t),-1e8),r.x,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=6000,maxfev=6000))
        except Exception as ex: continue
        if -r.fun>o[0]: o=(-r.fun,r.x)
    return o
def rare_val(sv,D,k,b):
    t=0.
    for q,d in zip(sv,D):
        if q==0: t+=d[5]*row(d[0]@k,b,*d[1:5])
        elif q<0: t+=d[5]*rare(b,*d[1:5])
    return t
def flat_val(sv,D,k):
    t=0.
    for q,d in zip(sv,D):
        x,l,s,e,r,n=d; m=x@k
        if l==-inf:
            if r<inf: continue
            if q==0: t+=n*(-np.exp(min(m,700)) if s>l else float(l1me(np.exp(min(m,700)))))
        else:
            if q==0: t+=n*row(m,0.,l,s,e,r)
            elif q<0: t+=n*rare(0.,l,s,e,r)
    return t
def limits(D,rng,ns=6):
    p=len(D[0][0]); R=[]
    for sv in signs_of(D,False):
        z=(sv==0).any()
        R.append(('rare',sv)+best(lambda t:rare_val(sv,D,t[:p],np.exp(np.clip(t[p],-30,30))),[np.r_[rng.normal(0,2,p),rng.normal(0,1)] for _ in range(ns)]))
    for sv in signs_of(D,True):
        R.append(('flat',sv)+best(lambda t:flat_val(sv,D,t),[rng.normal(0,2,p) for _ in range(ns)]))
    return R

def steep(D):
    p=len(D[0][0]); con=[]
    for i,(x,l,s,e,r,n) in enumerate(D):
        if s>l: con.append((i,x,s,-1))
        if e<r: con.append((i,x,e,1))
    out=[]
    for sg in itertools.product((0,1),repeat=len(con)):
        Au=[];bu=[];Ae=[];be=[]
        for (i,x,a,d),q in zip(con,sg):
            if q==0: Ae.append(np.r_[x,0.]);be.append(-a)
            else: Au.append(np.r_[-d*x,1.]);bu.append(d*a)
        res=linprog(np.r_[np.zeros(p),-1.],A_ub=Au or None,b_ub=bu or None,A_eq=Ae or None,b_eq=be or None,bounds=[(-1e3,1e3)]*p+[(0,1)])
        if res.status==0 and (res.x[-1]>1e-7 or not Au):
            out.append(([(D[i][0],D[i][5],d) for (i,x,a,d),q in zip(con,sg) if q==0],res.x[:p]))
    return out
def steep_val(T,k):
    return sum(-n*np.exp(min(x@k,700)) if d<0 else n*float(l1me(np.exp(min(x@k,700)))) for x,n,d in T)
