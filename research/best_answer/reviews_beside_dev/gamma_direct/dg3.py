"""Lemma 2 with R_2 and Corollary 1, against the third slope in 60 digits."""
import mpmath as mp,numpy as np; mp.mp.dps=60; r=np.random.default_rng([281228,2]); A=lambda k:k*k*mp.psi(1,k)-k; w1=w2=0
for i in range(120):
    k=mp.mpf(10)**float(r.uniform(-2.5,4)); q=max(1,1/mp.sqrt(k)); wc=mp.mpf(float(r.uniform(-5,1)))/ (mp.sqrt(k) if k>1 else 1)*(1 if i%2 else (1/k if k<1 else 1)); c=mp.exp(wc); a=float(r.uniform(-1,1)); hk=a/mp.sqrt(A(k)); ht=mp.sqrt(1-a*a)/mp.sqrt(k)*(1 if r.uniform()<.5 else -1); ka=mp.log(k)
    F=lambda t:mp.log1p(-mp.gammainc(mp.exp(ka+t*hk),0,mp.exp(ka+t*hk)*c/mp.exp(t*ht),regularized=True)); t0=mp.mpf(float(r.uniform()))/(500*q); d3=abs(mp.diff(F,t0,3,h=mp.mpf(10)**-15))
    P=lambda v:k*(mp.expm1(v)-v); H=lambda v:(1+P(v))**3*mp.exp((1+P(v))/100-P(v)); N=mp.gamma(k)*mp.exp(k)*k**-k; lo=min(wc,0)-(200/k if k<1 else 25/mp.sqrt(k)); B=mp.quad(H,mp.linspace(lo,wc,41)); S=mp.gammainc(k,k*c,regularized=True); R2=mp.exp(mp.mpf(".06")/S)/S**3*B/N; w2=max(w2,d3/(1030*q**3*R2))
print("third slope over the bound with R_2, at most",mp.nstr(w2,4))
