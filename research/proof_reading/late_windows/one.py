"""One late row by the joint likelihood of two causes, value and slopes, against 60 digits: laws whose hazards rise and fall, survival to the row from e^-50 to e^-1e18."""
import sys; sys.path.append(sys.argv[1])
import json,warnings,mpmath as mp,numpy as np,surpyval as sp; from autograd import grad; mp.mp.dps=60; M=mp.mpf; E=mp.exp
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
warnings.simplefilter("ignore"); erf=lambda z:mp.erfc(z/mp.sqrt(2))/2
HH={"Weibull":(lambda x,a,b:(x/a)**b,lambda x,a,b:b/a*(x/a)**(b-1)),"Gumbel":(lambda x,a,b:E((x-a)/b),lambda x,a,b:E((x-a)/b)/b),"Gompertz":(lambda x,a,b:b/a*mp.expm1(a*x),lambda x,a,b:b*E(a*x)),
 "Normal":(lambda x,a,b:-mp.log(erf((x-a)/b)),lambda x,a,b:mp.npdf((x-a)/b)/b/erf((x-a)/b)),"LogNormal":(lambda x,a,b:-mp.log(erf((mp.log(x)-a)/b)),lambda x,a,b:mp.npdf((mp.log(x)-a)/b)/b/x/erf((mp.log(x)-a)/b)),
 "LogLogistic":(lambda x,a,b:mp.log1p((x/a)**b),lambda x,a,b:b/x/(1+(x/a)**-b))}
def par(l,r,x,lg):   # parameters with a cumulative hazard near e^lg at x
    H=float(np.exp(lg))
    if l=="Weibull": b=10**r.uniform(-.3,1.5); return [x/H**(1/b),b]
    if l=="Gumbel": s=x*10**r.uniform(-2,0); return [x-s*lg,s]
    if l=="Gompertz": a=10**r.uniform(-2,.5)/x*5*float(r.choice([1,1,-1])); return [a,H*a/np.expm1(a*x)]
    z=np.sqrt(2*H); 
    if l=="Normal": s=x/(z+r.uniform(0,3)); return [x-s*z,s]
    if l=="LogNormal": s=10**r.uniform(-2,.3)*min(1,20/z*3); return [np.log(x)-s*z,s]
    b=H/r.uniform(.5,8); return [x*np.exp(-min(H/b,600)),b]
def exact(th,low,high,c,k,ent,laws):
    f=[(HH[l],th[2*i],th[2*i+1]) for i,l in enumerate(laws)]; H=lambda x:sum(h[0](x,a,b) for h,a,b in f); rate=lambda x,j:f[j][0][1](x,f[j][1],f[j][2]); g=H(ent)-H(low)
    if c==1: return g
    if c==0: return g+mp.log(rate(low,k))
    if k is None: return g+mp.log(-mp.expm1(H(low)-H(high)))
    R=rate(low,0)+rate(low,1); W=high-low; pts=[M(0)]+[q/R for q in (M("0.01"),M("0.1"),M("0.5"),1,2,4,8,15,30,60,120,300,1000,10**4) if q/R<W]+[W]; H0=H(low)
    return g+mp.log(mp.quad(lambda v:rate(low+v,k)*E(H0-H(low+v)),pts))
r=np.random.default_rng(int(sys.argv[2])); out=[]; names=list(HH)
while len(out)<int(sys.argv[3]):
    laws=[str(r.choice(names)) for _ in "ab"]; x=float(10**r.uniform(0,2)); lg=float(r.choice([r.uniform(4,7),r.uniform(5.5,12),r.uniform(12,40)])); th=par(laws[0],r,x,lg)+par(laws[1],r,x,lg+float(r.normal(0,2)))
    c=int(r.choice([-1,2,2,0,1])); k=None if c==1 or r.random()<.15 and c!=0 else int(r.integers(2)); ent=x; low=x if c==-1 or r.random()<.4 else x*(1+10**float(r.uniform(-12,-1))); high=low if c in(0,1) else low*(1+10**float(r.uniform(-14,0))); 
    if c==0 or c==1: high=low
    if high<=low and c in (-1,2): continue
    row=np.array([[low if c!=-1 else high,high]])
    try:
        e=exact([M(v) for v in th],M(low),M(high),c,k,M(ent),laws)
        if not mp.isfinite(e) or abs(e)>1e9: continue
        D=[getattr(sp,l) for l in laws]; d=J.prepare(["a","b"],D,row,np.array([c]),np.ones(1),np.array(["ab"[k] if k is not None else None],dtype=object),np.array([[ent,np.inf]])); t=np.array(th); d.adapt(t); got=-float(J.neg_ll(t,d)); s=-np.asarray(grad(J.neg_ll)(t,d))
        se=[float(mp.diff(lambda u,j=j:exact([u if i==j else M(th[i]) for i in range(4)],M(low),M(high),c,k,M(ent),laws),M(th[j]),h=abs(M(th[j]))*M(10)**-18)) for j in range(4)]
    except Exception as err: out.append([laws,th,[ent,low,high,c,k],"err "+type(err).__name__+str(err)[:80]]); continue
    f=[HH[l][0](M(low),M(th[2*i]),M(th[2*i+1])) for i,l in enumerate(laws)]; h0=float(sum(f)); sc=np.abs(se)+1e-7*max(1,max(abs(np.array(se)*np.array(th))))/np.abs(th); out.append([laws,th,[ent,low,high,c,k],abs(got-float(e)),float(np.max(np.abs(s-se)/sc)),h0,float(e),got,s.tolist(),se]); json.dump(out,open(sys.argv[4],"w"))
