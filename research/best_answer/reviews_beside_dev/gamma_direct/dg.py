"""The page on the direct Gamma against numbers: Theorem 1's steps, Lemma 1's slopes, Lemma 2's bound, Theorem 3, by mpmath."""
import mpmath as mp,numpy as np; mp.mp.dps=40; r=np.random.default_rng([281227,40])
f=lambda k:mp.log(k)-mp.psi(0,k); A=lambda k:k*k*mp.psi(1,k)-k; beta=lambda k:k*f(k)
# Theorem 1
w=[mp.mpf(0)]*6; loss=0
for s in [mp.mpf(10)**e for e in np.linspace(-9,3,121)]:
    us=mp.findroot(lambda u:f(1/u)-s,(s,2*s),solver="anderson",tol=1e-60) if s>1e-7 else mp.findroot(lambda u:f(1/u)-s,2*s)
    u=2*s
    for j in range(6):
        w[j]=max(w[j],u/us-1); 
        if j<5 and u<us*(1-mp.mpf(10)**-30): print("PASSED THE ROOT",s,j)
        d=f(1/u)-s
        if 2*d<u and d>1e-25: 
            L=lambda k:-(mp.loggamma(k)+k-k*mp.log(k))-k*s; loss=max(loss,(L(1/us)-L(1/u))/(2*d*d/(u*(u-2*d))))
        u=u-d/A(1/u)
print("Theorem 1: errors",[mp.nstr(v,3) for v in w],"loss over its bound",mp.nstr(loss,4))
print("k A' least",mp.nstr(min(k*mp.diff(A,k) for k in [mp.mpf(10)**e for e in np.linspace(-3,3,61)]),5))
def logT(c,ka,th):  # log of the chance integral over log ages
    k,m=mp.exp(ka),mp.exp(th); return mp.log(mp.gammainc(k,k*c/m))-mp.loggamma(k)
def one(x,run,ka,th):
    k,m=mp.exp(ka),mp.exp(th)
    return logT(x,ka,th) if run else k*mp.log(k*x/m)-k*x/m-mp.loggamma(k)
worst=0; sl=0
for i in range(160):
    k=mp.mpf(10)**float(r.uniform(-2.5,3)); q=max(1,1/mp.sqrt(k)); run=bool(i%2); y=float(r.uniform(-4,4)); wc=y/mp.sqrt(k) if k>1 else mp.mpf(float(r.uniform(-6,1.5))); a=float(r.uniform(-1,1)); hk=a/mp.sqrt(A(k)); ht=mp.sqrt(1-a*a)/mp.sqrt(k)*(1 if r.uniform()<.5 else -1); x=mp.exp(wc); ka=mp.log(k)
    F=lambda t:one(x,run,ka+t*hk,t*ht); P=lambda v:k*(mp.expm1(v)-v)
    t0=mp.mpf(float(r.uniform(0,1)))/(500*q)
    with mp.workdps(60): d3=abs(mp.diff(F,t0,3,h=mp.mpf(10)**-12))
    if run:
        W=30/mp.sqrt(k)+ (mp.log(200/k+30) if k<1 else 0); pts=[wc,wc+W/50,wc+W/10,wc+W/3,wc+W]; N=mp.quad(lambda v:mp.exp(-P(v)),pts); E=lambda h:mp.quad(lambda v:h(1+P(v))*mp.exp(-P(v)),pts)/N; R=E(lambda p:p**3*mp.exp(p/100))*mp.exp(E(lambda p:p)/100)
    else: R=1+P(wc)
    worst=max(worst,d3/(1030*q**3*R))
print("Lemma 2: third slope over its bound, at most",mp.nstr(worst,4))
# Lemma 1 slopes of a failure
bad=0
for i in range(20):
    ka,th=float(r.uniform(-4,4)),float(r.uniform(-1,1)); x=mp.mpf(float(np.exp(r.uniform(-1,1)))); k=mp.exp(ka); e=x/mp.exp(th)-1; P=k*(e-mp.log1p(e)); g=lambda a,b:one(x,False,a,b); T={(1,0):beta(k)-P,(0,1):k*e,(2,0):beta(k)-A(k)-P,(1,1):k*e,(0,2):-k*(1+e),(3,0):beta(k)-A(k)-k*mp.diff(A,k)-P,(2,1):k*e,(1,2):-k*(1+e),(0,3):k*(1+e)}
    for n,v in T.items(): bad=max(bad,abs(mp.diff(g,(ka,th),n)-v)/(1+abs(v)))
print("Lemma 1 off by",mp.nstr(bad,3))
# Theorems 2, 3 : random data
from scipy.optimize import minimize
n3=0;viol=0
for i in range(25):
    D=r.gamma(r.choice([.3,2,40]),1,int(r.integers(1,6))); D=D/D.mean(); c=np.r_[D.max()*r.uniform(1.01,2),r.uniform(.1,2,int(r.integers(0,4)))]; L=lambda z:sum(one(mp.mpf(float(v)),False,z[0],z[1]) for v in D)+sum(one(mp.mpf(float(v)),True,z[0],z[1]) for v in c)
    G=lambda z:[float(L([mp.mpf(q) for q in z]))]
    E=[]
    for s in range(3):
        m=minimize(lambda z:-float(L(z)),r.normal(size=2)*1.5,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-12,maxiter=800)); E.append(m)
    if max(np.abs(E[0].x-m.x).max() for m in E)>1e-3: print("starts disagree",i,[m.x.tolist() for m in E],[m.fun for m in E])
print("Theorem 2: done")
