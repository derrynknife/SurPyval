"""Lemma 3: the bound on the net used, and the real error of 12 places on whole and cut pieces, in 50 digits."""
import numpy as np,mpmath as mp,surpyval.univariate.parametric.fitters.direct_gamma as d; mp.mp.dps=50; np.seterr(all="ignore"); r=np.random.default_rng([281228,9])
ks=np.geomspace(1e-5,1e13,500); o=[(d._off(k,d._net(k,m)),k,m) for k in ks for m in(0.,3.,50.,599.)]; print("largest bound",max(o),"at shapes 1e-3 to 1e6",max(q for q in o if 1e-3<q[1]<1e6)); bad=[q for q in o if not q[0]<=1e-6]; print("above 1e-6 or nan",len(bad),bad[:3])
print("pieces, most:",max(len(d._net(k,599.)) for k in ks))
G=[]                          # Gauss places in 50 digits
for j in range(12):
    z=mp.findroot(lambda t:mp.legendre(12,t),float(np.polynomial.legendre.leggauss(12)[0][j])); G.append((z,2/((1-z*z)*mp.diff(lambda t:mp.legendre(12,t),z)**2)))
w=0
for i in range(150):
    k=10**r.uniform(-3,6); N=d._net(k,10**r.uniform(-1,2.5)); j=int(r.integers(len(N)-1)); a,b=sorted((N[j],N[j+1]) if i%2 else r.uniform(N[j],N[j+1],2)); K=mp.mpf(k); a,b=mp.mpf(a),mp.mpf(b); be=K*(mp.log(K)-mp.psi(0,K)); q=max(1,1/mp.sqrt(K)); P=lambda v:K*(mp.expm1(v)-v); base=P(a)
    for f,p in((lambda v:1,0),(lambda v:be-P(v),1),(lambda v:mp.sqrt(K)*mp.expm1(v)/q,1),(lambda v:(be-P(v))**2,2),(lambda v:K*mp.expm1(v)**2/q**2,2),(lambda v:(1+P(v))**3*mp.exp((1+P(v))/100),3)):
        g=lambda v:f(v)*mp.exp(base-P(v)); I=mp.quad(g,mp.linspace(a,b,4)); S=(b-a)/2*sum(c*g((a+b)/2+(b-a)/2*z) for z,c in G); R=mp.quad(lambda v:(1+P(v))**p*mp.exp(base-P(v)),[a,b]) if p<3 else I
        e=abs(S-I)/R; w=max(w,e/d._off(k,N))
print("real error over the bound, at most",mp.nstr(w,4))
