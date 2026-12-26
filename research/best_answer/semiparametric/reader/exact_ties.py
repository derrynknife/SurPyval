# exact ties: Theorem 10's bound with coarse steps, and the code's value and slope against the sum over subsets in 150 digits
import sys,time,itertools,mpmath as mp,numpy as np
from surpyval.univariate.regression.proportional_hazards import cox_likelihood as k
mp.mp.dps=150; rng=np.random.default_rng([9,int(sys.argv[1])]); t0=time.time(); n=bad=0; tight=mp.mpf(0); ev=eg=0; nb=0
def exact(a,W,p):   # int e^-t prod(1-e^{-c t}) = sum over subsets (-1)^|S| /(1+c(S))
    tot=mp.mpf(0); d=len(a)
    for m in range(2**d):
        S=[i for i in range(d) if m>>i&1]; tot+=(-1)**len(S)/(1+sum(a[i] for i in S)/W)
    return tot
while time.time()-t0<35:
    d=int(rng.integers(2,8)); w=int(rng.integers(1,10)); sc=float(rng.choice([.3,2,8])); Zd=rng.normal(size=(d,1)); Zw=rng.normal(size=(w,1)); b=sc
    val,g,_=k._exact_tie_term(Zd[:,0]*b,Zd,Zw[:,0]*b,Zw)
    f=lambda b:mp.log(exact([mp.exp(b*mp.mpf(float(z))) for z in Zd[:,0]],sum(mp.exp(b*mp.mpf(float(z))) for z in Zw[:,0]),1))
    L=f(mp.mpf(b)); ev=max(ev,abs(float(val-L))/(1+abs(float(L)))); eg=max(eg,abs(float(g[0]-mp.diff(f,mp.mpf(b))))); n+=1
    c=[mp.exp(mp.mpf(float(b*z))) for z in Zd[:,0]]; W=sum(mp.exp(mp.mpf(float(b*z))) for z in Zw[:,0]); c=[q/W for q in c]
    h=mp.mpf(float(rng.uniform(.4,2))); al=mp.mpf(float(rng.uniform(.3,1.5)))
    F=lambda u:mp.exp(u-mp.exp(u))*mp.fprod(-mp.expm1(-q*mp.exp(u)) for q in c)
    off=mp.mpf(float(rng.random())); s=h*mp.fsum(F(h*(j+off)) for j in range(-int(60/h),int(7/h)))
    er=abs(s-mp.exp(L))/mp.exp(L); eps=2*mp.cos(al)**-(d+1)/mp.expm1(2*mp.pi*al/h); nb+=1; bad+=er>eps; tight=max(tight,er/eps)
print(sys.argv[1],"code: n",n,"value off (rel)",ev,"slope off",eg,"| bound broken",bad,"of",nb,"nearest",mp.nstr(tight,3))
