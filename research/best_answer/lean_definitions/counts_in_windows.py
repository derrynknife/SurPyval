"""The definitions of the Lean files for Theorems 16 to 31 of counts.rst against the package, on random rows."""
import numpy as np, warnings
from math import inf, log, exp
import surpyval as sp
from scipy.integrate import quad
from scipy.special import gammaln, gammainc
warnings.filterwarnings("ignore")
rng=np.random.default_rng(29122031)
# --- BetaGeometric in windows, the page's a = alpha, b = beta
def beta_ll(rows,a,b):
    rho=lambda j:(b+j)/(a+b+j)
    lr=lambda s,t:np.prod([rho(j) for j in range(s,t+1)])
    t=0
    for s,e_,en,d,n in rows:
        t+=n*sum(log(rho(j)) for j in range(en,s))
        if e_<inf: t+=n*log(1-lr(s,int(e_)))
        if d<inf: t-=n*log(1-lr(en,int(d)))
    return t
def neg_ll(rows,r,p):
    q=1-p; a=r*q; w=0
    for s,b,e,d,n in rows:
        def mass(lo,hi):
            m=1.;tot=0;y=e
            top=hi if hi<inf else 6000
            while y<=top:
                if y>=lo: tot+=m
                m*=(a+q*y)/(y+1); y+=1
            return tot
        w+=n*(log(mass(s,b))-log(mass(e,d)))
    return w
def draw():
    rows=[];X=[];C=[];N=[];TL=[];TR=[]
    for _ in range(rng.integers(5,10)):
        e=int(rng.choice([0,0,1,2,4])); d=inf if rng.random()<.5 else e+int(rng.integers(2,9))
        hi=d if d<inf else e+8
        kind=rng.choice(["x","l","r","i"]); n=int(rng.integers(1,5))
        if kind=="x": s=b=int(rng.integers(e,hi+1)); x=(s+1,s+1);c=0
        if kind=="l": s=e;b=int(rng.integers(e,hi)); x=(b+1,b+1);c=-1
        if kind=="r": s=int(rng.integers(e+1,hi+1));b=d;x=(s,s);c=1
        if kind=="i":
            s=int(rng.integers(e,hi)); b=int(rng.integers(s+1,hi+1)); x=(s,b+1);c=2
            if s==e and b==d: continue
        rows.append((s,b,e,d,n)); X.append(x);C.append(c);N.append(n);TL.append(e);TR.append(d+1)
    return rows,X,C,N,TL,TR
for name,fn,par in (("BetaGeometric",beta_ll,lambda:(rng.uniform(.3,4),rng.uniform(.3,8))),("NegativeBinomial",neg_ll,lambda:(rng.uniform(.3,5),rng.uniform(.1,.9)))):
    w=0;k=0;bad={}
    for rep in range(60):
        rows,X,C,N,TL,TR=draw()
        try: m=getattr(sp,name).fit(np.array(X,float),c=C,n=N,tl=TL,tr=TR)
        except Exception as ex: bad[str(ex)[:60]]=bad.get(str(ex)[:60],0)+1; continue
        for _ in range(3):
            q=par(); got=m.log_likelihood_at(q); mine=fn(rows,*q); w=max(w,abs(got-mine)/(1+abs(mine)));k+=1
    print(name,k,"%.1e"%w,bad)
# --- PromotionTime
from scipy import stats
Phi=stats.norm.cdf
dens={
"Weibull":(lambda a,b:(lambda x:b/a*(x/a)**(b-1)*exp(-(x/a)**b)),lambda:(rng.uniform(2,9),rng.uniform(.8,3))),
"Gamma":(lambda a,b:(lambda x:exp(a*log(b)+(a-1)*log(x)-b*x-gammaln(a))),lambda:(rng.uniform(1,5),rng.uniform(.2,2))),
"LogNormal":(lambda m,s:(lambda x:exp(-((log(x)-m)/s)**2/2)/(s*x*(2*np.pi)**.5)),lambda:(rng.uniform(.5,2),rng.uniform(.3,1))),
"Rayleigh":(lambda s:(lambda x:x/s**2*exp(-x*x/(2*s*s))),lambda:(rng.uniform(2,8),)),
"InverseGaussian":(lambda m,l:(lambda x:(l/(2*np.pi*x**3))**.5*exp(-l*(x-m)**2/(2*m*m*x))),lambda:(rng.uniform(2,8),rng.uniform(3,20))),
"LogLogistic":(lambda a,b:(lambda x:b/a*(x/a)**(b-1)/(1+(x/a)**b)**2),lambda:(rng.uniform(2,8),rng.uniform(1,4))),
"BirnbaumSaunders":(lambda a,b:(lambda x:(x+b)/(2*a*b**.5*x**1.5)*exp(-((x-b)/(a*(x*b)**.5))**2/2)/(2*np.pi)**.5),lambda:(rng.uniform(.3,1.2),rng.uniform(2,8))),
"ExpoWeibull":(lambda a,b,m:(lambda x:m*b/a*(x/a)**(b-1)*(1-exp(-(x/a)**b))**(m-1)*exp(-(x/a)**b)),lambda:(rng.uniform(2,8),rng.uniform(1,3),rng.uniform(.8,2))),
}
for fam,(mk,par) in dens.items():
    w=0;k=0;ww=0;bad={}
    for rep in range(8):
        rows=[]
        for _ in range(8):
            e=float(rng.choice([0,0,0,1.])); x=e+float(rng.uniform(.3,9)); rows.append((x,e,int(rng.integers(1,4)),rng.random()<.6))
        try: m=sp.PromotionTime(getattr(sp,fam)).fit([r[0] for r in rows],c=[0 if r[3] else 1 for r in rows],n=[r[2] for r in rows],tl=[r[1] for r in rows])
        except Exception as ex: bad[str(ex)[:60]]=bad.get(str(ex)[:60],0)+1; continue
        for _ in range(3):
            q=par(); th=float(rng.uniform(.3,3)); f=mk(*q); F=lambda x:quad(f,0,x,epsabs=1e-12,epsrel=1e-12,limit=200)[0] if x>0 else 0.
            mine=sum(n*(log((th*f(x) if fl else 1)*exp(-th*F(x)))-log(exp(-th*F(e)))) for x,e,n,fl in rows)
            got=m.log_likelihood_at((*q,th)); w=max(w,abs(got-mine)/(1+abs(mine)));k+=1
            if fam=="Weibull" and all(r[1]==0 for r in rows):
                a,b=q; Q=a**-b; ka=log(th*Q)
                W=sum(n*((log(b)+(b-1)*log(x)+ka-Q*x**b if fl else 0)-exp(ka)*(1-exp(-Q*x**b))/Q) for x,e,n,fl in rows); ww=max(ww,abs(W-got)/(1+abs(got)))
    print("PromotionTime",fam,k,"%.1e"%w,"WLik %.1e"%ww if fam=="Weibull" else "",bad)
