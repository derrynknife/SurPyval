"""Theorems 6 to 9 of weibull_direct_late.rst. Seed 41271, fixed first."""
import numpy as np
from scipy.optimize import brentq,minimize_scalar
from scipy.integrate import quad
from scipy.stats import norm,gamma
r=np.random.default_rng(41271)
def E(a,x,n,t,p,g0): # moments of (g-g0)^p under e^{t g}, by quadrature nodes
    X,W=np.polynomial.legendre.leggauss(60);s=(a+x)[:,None]/2+(x-a)[:,None]/2*X;w=n[:,None]*(x-a)[:,None]/2*W*np.exp(t*(s-x.max() if t>0 else s-a.min()));I=w.sum();return I,(w*(s-g0)**p).sum()/I
b6=w1=0;cnt=0;rn=0;rt=0
for t in range(1500):
    k=int(r.integers(2,20));x=np.sort(r.weibull(np.exp(r.normal(0,.7)),k))*10;a=np.where(r.random(k)<r.choice([0,.5,1]),x*r.random(k),0);F=r.random(k)<.6;F[0]=True;n=r.integers(1,4,k).astype(float)
    gb=(n[F]*x[F]).sum()/n[F].sum();al,M=a.min(),x.max();R=M-al
    has=not np.all(x[F]==M);f=lambda q:E(a,x,n,q,1,gb)[1]
    if not has:continue
    cnt+=1;f0=f(0.);l=4*abs(f0)/R**2;s=-np.sign(f0);e=l
    if f(s*l)*f0<-1e-13:b6+=1
    while f(s*e)*f0>0 and e*R<300:e*=2
    if e*R>=300:cnt-=1;continue
    q=brentq(f,*sorted([0,s*e]),xtol=1e-14);rise=(n*(x**2-a**2)).sum()/2/(n*(x-a)).sum()<gb;b6+=rise!=(q>0)
    m,v,c=(E(a,x,n,q,1,0)[1],None,None);v=E(a,x,n,q,2,m)[1];c=E(a,x,n,q,3,m)[1];w1=max(w1,abs(c)/(R*v))
    # the log-likelihood itself, against places round about
    def ll(q):
        I,_=E(a,x,n,q,0,0);return -n[F].sum()*(np.log(I)+q*((M if q>0 else al)*1-gb)) if 0 else -n[F].sum()*(np.log(I)+(q*M if q>0 else q*al)-q*gb)
    b6+=any(ll(q+d/R)>ll(q)+1e-10 for d in(-20,-3,-.3,-.01,.01,.3,3,20))
print('Theorem 6 (Gompertz): samples',cnt,'faults',b6,'|F\'\'| over R F\' at most',round(w1,4),flush=True)
# Theorem 9 and 8(a): Weibull with a limited share, T=1
def prof(b,t,r_,m):
    N=r_+m;c0=-np.log(1-r_/N);s=np.exp(b*t).sum();L=lambda c:r_*np.log(b*c)+b*t.sum()-c*(s+m)
    c=r_/(s+m)
    if c<=c0:return L(c),1.
    g=lambda c:r_/c-s-r_/np.expm1(c);hi=c0*2
    while g(hi)>0:hi*=2
    c=brentq(g,c0*(1-1e-9),hi) if g(c0*(1-1e-9))>0 else c0
    p=r_/N/-np.expm1(-c);return r_*np.log(p*b*c)+b*t.sum()-c*s+m*np.log1p(p*np.expm1(-c)),p
wrong=two=high=0;K=0;below=[]
for t in range(500):
    r_=int(r.integers(2,30));m=int(r.integers(1,30)) if t%2 else 1;x=r.random(r_)**np.exp(r.normal(0,.6));t_=np.log(x)
    if t%3==0:t_=t_+(-t_.max())*r.random()
    G=np.exp(np.linspace(-6,min(6,np.log(60/max(1e-9,-t_.max()))),3000));v=np.array([prof(b,t_,r_,m)[0] for b in G]);i=[j for j in range(1,2999) if v[j]>v[j-1] and v[j]>=v[j+1]]
    b1=brentq(lambda b:1/b+t_.mean()-(t_*np.exp(b*t_)).sum()/(np.exp(b*t_).sum()+m),1e-6,1e6);c1=r_/(np.exp(b1*t_).sum()+m);no=-np.expm1(-c1)<=r_/(r_+m)
    K+=1;ps=[prof(G[j],t_,r_,m)[1] for j in i];top=int(np.argmax(v));has1=any(p==1 for p in ps);near=abs(-np.expm1(-c1)-r_/(r_+m))<1e-3
    if not near:wrong+=has1!=no;high+=(prof(G[top],t_,r_,m)[1]==1)!=no
    if len(i)!=1:
        if r_/(r_+m)>=.9503:two+=1
        else:below.append((r_,m,len(i)))
print('Theorem 9: samples',K,'| a peak at p=1 against the rule, wrong',wrong,'| not one peak with r/N>=0.9503',two,'| plain best against (6), differs',high,'| other counts below',below[:5])
# Theorem 8 (d), Normal and 8 (b)
from scipy.optimize import minimize
bad=0;kk=0
for t in range(60):
    r_=int(r.integers(4,25));m=int(r.integers(1,20));T=1.;x=np.minimum(r.normal(0,r.choice([.6,1.,2.]),400),9);x=x[x<T][:r_]
    f=lambda q:-(norm.logpdf(x,q[0],np.exp(q[1])).sum()+m*norm.logsf(T,q[0],np.exp(q[1])))
    z=minimize(f,[x.mean(),0],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12,maxiter=4000));F1=norm.cdf(T,z.x[0],np.exp(z.x[1]))
    g=lambda q:-(len(x)*-np.logaddexp(0,-q[2])+norm.logpdf(x,q[0],np.exp(q[1])).sum()+m*np.log1p(-norm.cdf(T,q[0],np.exp(q[1]))/(1+np.exp(-q[2]))))
    w=min((minimize(g,[z.x[0]+d,z.x[1],s],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=8000,maxfev=8000)).fun for d in(0,-.5) for s in(0,3)))
    kk+=1;bad+=(w<z.fun-1e-7)!=(F1>len(x)/(len(x)+m)+1e-9) and abs(F1-len(x)/(len(x)+m))>2e-3
print('Theorem 8 (d), Normal: samples',kk,'against the rule',bad)
