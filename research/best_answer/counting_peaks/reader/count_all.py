# Own likelihood (dense scan, long double) against the count; seed fixed first: 88421
import sys, warnings, numpy as np
warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.parametric.fitters import _curve_count as cc, _one_curve as oc
L=np.longdouble; inf=np.inf
def logE(b,a,e):          # log int_a^e exp(b y), b>0 ; a may be -inf
    with np.errstate(all="ignore"):
        d=np.where(np.isfinite(a),e-a,inf); return b*e+np.log(-np.expm1(-b*d))-np.log(b)
def eta(z): 
    z=np.minimum(z,L(11000)); return np.where(z<1e-12,1-z/2,z/np.expm1(np.maximum(z,L(1e-12))))
def mean(b,a,e):
    d=np.where(np.isfinite(a),e-a,L(1)); u=np.minimum(b*d,L(11000))
    r=np.where(np.isfinite(a),d/np.expm1(u),0); return e-1/b+r
class Own:
    def __init__(s,l,p,q,r,ex,n):
        s.l,s.p,s.q,s.r=(np.asarray(v,dtype=L) for v in (l,p,q,r)); s.ex=np.asarray(ex); s.n=np.asarray(n,dtype=L)
        s.h0=s.p>s.l; s.h1=~s.ex&np.isfinite(s.q); s.h2=np.isfinite(s.r)
    def parts(s,b):
        b=np.asarray(b,dtype=L)[:,None]; f=lambda h,a,e:(np.where(h,logE(b,a,np.where(h,e,0)),-inf),np.where(h,mean(b,np.where(h,a,-1),np.where(h,e,0)),0))
        return f(s.h0,s.l,s.p),f(s.h1,s.p,s.q),f(s.h2,s.l,s.r)
    def lc(s,P,c):
        c=c[:,None]; e=lambda x:np.exp(np.minimum(x+c,L(9000)))
        return (s.n*(-np.where(s.h0,e(P[0][0]),0)+s.ex+np.where(s.h1,eta(e(P[1][0])),0)-np.where(s.h2,eta(e(P[2][0])),0))).sum(1)
    def best(s,b):
        P=s.parts(b); top=np.max([x[0].max(1) for x in P],0)
        lo=-top-20; hi=-P[0][0].max(1)+np.log(s.n.sum())+5
        bad=~(s.lc(P,lo)>0)
        for _ in range(75):
            m=(lo+hi)/2; up=s.lc(P,m)>0; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        c=(lo+hi)/2; cc_=c[:,None]; e=lambda x:np.exp(np.minimum(x+cc_,L(9000)))
        t=[-np.where(s.h0,e(P[0][0])*P[0][1],0), s.ex*np.where(s.ex,s.p,0), np.where(s.h1,eta(e(P[1][0]))*P[1][1],0), -np.where(s.h2,eta(e(P[2][0]))*P[2][1],0)]
        # origin at the last age p, to lose no digits
        g=(s.n*sum(t)).sum(1); size=(s.n*sum(abs(x) for x in t)).sum(1)
        return c,np.where(bad,np.nan,g),size
THREE=dict(x=None)
def rows(rng,kind):
    m=int(rng.integers(2,9)); out=[]
    pool=np.sort(rng.normal(size=5))*rng.choice([.3,1,3])
    for _ in range(m):
        y=np.sort(rng.choice(pool,4,replace=False)) if kind%2 else np.sort(rng.normal(size=4))*rng.choice([.3,1,3])
        l=-inf if rng.random()<.5 else y[0]; r=inf if rng.random()<.5 else y[3]
        t=rng.integers(5)
        if t==0: p=q=y[1]; ex=True
        elif t==1: p,q,ex=y[1],y[2],False
        elif t==2: p,q,ex=l,y[2],False
        elif t==3: p,q,ex=y[1],r,False
        else: p=q=y[2]; ex=True
        if rng.random()<.15 and t==1 : q=r
        out.append((l,p,q,r,ex,int(rng.integers(1,60))))
    return [np.array(v) for v in zip(*out)]
def curve(R):
    l,p,q,r,ex,n=R
    x=np.array([[p[i],q[i]] for i in range(len(p))]); c=np.zeros(len(p),int)
    for i in range(len(p)):
        if ex[i]: c[i]=0
        elif np.isinf(p[i]) and p[i]<0: c[i]=-1; x[i]=q[i]
        elif q[i]==r[i] and r[i]==inf: c[i]=1; x[i]=p[i]
        else: c[i]=2
    return oc.curve_of(sp.Gumbel,sp.SurpyvalData(x=x,c=c,n=n,tl=l,tr=r))
