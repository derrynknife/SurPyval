"""Theorems 19, 20 and Corollary 12 of truncated_regressions.rst: each kind of row, each side, against members far out, 60 digits. Seed 1920, fixed first."""
import numpy as np, mpmath as mp
mp.mp.dps=80;f=mp.mpf;r=np.random.default_rng(1920);inf=mp.inf
def phi(z,N): return mp.ncdf(z) if N else 1/(1+mp.exp(-z))
def pdf(z,N): return mp.npdf(z) if N else mp.exp(-z)/(1+mp.exp(-z))**2
def ch(a,b,mu,B,N):
    "chance between two ages, from the side that keeps the digits"
    x=-inf if a==-inf else mu+B*a;y=inf if b==inf else mu+B*b
    if x!=-inf and x>0: return (phi(-x,N))-(0 if y==inf else phi(-y,N))
    return (1 if y==inf else phi(y,N))-(0 if x==-inf else phi(x,N))
def row(w,mu,B,N):
    l,s,e,R,ex=w;D=ch(l,R,mu,B,N)
    return mp.log((B*pdf(mu+B*s,N) if ex else ch(s,e,mu,B,N))/D)
def expo(a,b,H): # integral of e^{-H v}
    if H==0:return b-a
    return (mp.exp(-H*a)-(0 if b==inf else mp.exp(-H*b)))/H if a!=-inf else -mp.exp(-H*b)/H
def share(w,H):
    l,s,e,R,ex=w;return mp.log((mp.exp(-H*s) if ex else expo(s,e,H))/expo(l,R,H))
def rows():
    for l in(-inf,f('.1')):
        for R in(inf,f('1.1')):
            yield 'exact',(l,f('.4'),f('.4'),R,1);yield 'range',(l,f('.4'),f('.7'),R,0);yield 'running',(l,f('.4'),R,R,0);yield 'found failed',(l,l,f('.7'),R,0)
bad=0;most=0
def cmp(name,w,got,want):
    global bad,most
    ok=got<-25 if want==-inf else abs(got-want)<1e-3
    if want!=-inf:most=max(most,abs(got-want))
    if not ok:bad+=1;print('DIFFERS',name,[mp.nstr(x,3) for x in w[:4]],mp.nstr(got,8),mp.nstr(want,8))
for k,w in rows():
    l,s,e,R,ex=w;start=l==-inf;open_=R==inf;alive=k!='found failed';fail=k!='running'
    for sg in(-1,1):   # tail ways, b = 1.7
        B=f('1.7');got=row(w,f(60*sg),B,0)
        if sg>0: want=-inf if start and alive else (0 if start else share(w,B))
        else: want=-inf if open_ and fail else (0 if open_ else share(w,-B))
        cmp('logistic tail %+d %s'%(sg,k),w,got,want)
    for mu in(f('-.6'),f('.8'),f(30)): # flat, logistic
        got=row(w,mu,f(10)**-14,0)
        if start and open_: want=-inf if k in('exact','range') else mp.log(phi(-mu,0) if k=='running' else phi(mu,0))
        elif open_: want=-inf if fail else 0
        elif start: want=-inf if alive else 0
        else: want=mp.log((1 if ex else e-s)/(R-l))
        cmp('logistic flat '+k,w,got,want)
    for H in(f('-1.3'),f(0),f('.9')): # exponential, normal
        B=f(10)**-15;k0=f('.4');got=row(w,H/B+k0,B,1)
        if start and open_:
            if k in('exact','range'):want=-inf
            elif H==0:want=mp.log(phi(-k0,1) if k=='running' else phi(k0,1))
            else:want=0 if (H<0)==(k=='running') else -inf
        elif open_: want=share(w,H) if H>0 else (-inf if fail else 0)
        elif start: want=share(w,H) if H<0 else (-inf if alive else 0)
        else: want=share(w,H)
        cmp('normal exponential '+k,w,got,want)
    if not ex:  # steep, both laws
        for t in(f('.4'),f('.55'),f('.7')):
            if (alive and s>t) or (fail and e<t):continue
            for N in(0,1):
                B=f(300);k0=f('.4');want=(mp.log(phi(-k0,N)) if alive and s==t else 0)+(mp.log(phi(k0,N)) if fail and e==t else 0)
                cmp('steep '+k,w,row(w,k0-B*t,B,N),want)
print('rows and ways that differ',bad,'| largest error of a finite one',mp.nstr(most,3))
# Corollary 12
from scipy.optimize import minimize
from scipy.stats import norm
q=np.log(1.1);v=np.r_[np.full(9,q),np.log(100)];T=v.sum();L=2*(10*np.log(10/T)-10);print('L*',L,'T',T)
def lo(p):
    b=np.exp(p[0]);return -sum((np.log(b)-b*v-m+np.logaddexp(0,m)*1.0*1+np.logaddexp(0,-m)*0-2*np.logaddexp(0,-m-b*v)+0*m).sum() for m in p[1:]) if 0 else -sum((np.log(b)-b*v+np.logaddexp(0,-m)-2*np.logaddexp(0,-m-b*v)).sum() for m in p[1:])
def no(p):
    b=np.exp(p[0]);return -sum((np.log(b)+norm.logpdf(m+b*v)-norm.logsf(m)).sum() for m in p[1:])
for nm,g in(('logistic',lo),('normal',no)):
    best=-1e9
    for _ in range(150):
        z=minimize(g,[r.normal(0,2),*r.normal(0,4,2)],method='Nelder-Mead',options=dict(maxiter=6000,maxfev=6000,xatol=1e-9,fatol=1e-12));best=max(best,-z.fun)
    print(nm,'highest member found less L*',best-L)
