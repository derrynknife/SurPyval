"""The log chance of a range and its five slopes beside 60 digits, by law, over all sizes."""
import numpy as np,mpmath as mp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=60
import surpyval.univariate.parametric.fitters.direct_moments_and_spacings as d
r=np.random.default_rng([9950,1])
def G(nm):
    if nm=="normal": return (lambda z:mp.ncdf(z)),(lambda z:mp.ncdf(-z)),(lambda z:mp.npdf(z)),(lambda z:-z*mp.npdf(z))
    if nm=="logistic": s=lambda z:1/(1+mp.exp(-z)); t=lambda z:1/(1+mp.exp(z)); return s,t,(lambda z:s(z)*t(z)),(lambda z:s(z)*t(z)*(t(z)-s(z)))
    e=mp.exp; return (lambda z:-mp.expm1(-e(z))),(lambda z:e(-e(z))),(lambda z:e(z-e(z))),(lambda z:e(z-e(z))*(1-e(z)))
for nm,law in (("normal",d._NORMAL),("logistic",d._LOGISTIC),("smallest",d._SMALLEST)):
    F,S,f,g=G(nm); P=[];W=[]
    for _ in range(1500):
        k=r.integers(4); w=10**r.uniform(-14,1.5) if k<3 else r.uniform(.001,.6); p=[r.normal()*2,r.uniform(-35,35) if nm!="smallest" else r.uniform(-60,6),r.uniform(-300,300) if nm!="smallest" else r.uniform(-300,6.4),r.uniform(-6,6)][k]
        if k==3: w=min(w,.5/(1+abs(p))*r.uniform(.05,1.2))
        P.append(p);W.append(w)
    p,w=np.array(P),np.array(W); got=np.array(law.between(p,w)); worst=[(0,)]*6; bad=0
    for i in range(len(p)):
        a=mp.mpf(p[i]); q=a+mp.mpf(w[i]); C=(F(q)-F(a)) if q<0 else S(a)-S(q)
        if C==0: continue
        A,Bq,ga,gb=f(a)/C,f(q)/C,g(a)/C,g(q)/C
        true=[mp.log(C),Bq-A,Bq,(gb-ga)-(Bq-A)**2,gb-Bq*(Bq-A),gb-Bq**2]
        for j in range(6):
            # size: a slope matters beside those it is added to (1/w for w, 1/w^2 for ww; 1 + |p| for p)
            size=[max(1,abs(true[0])),max(1,abs(true[1])),max(1,abs(true[2])),max(1,abs(true[3])),max(1,abs(true[4])),max(1,abs(true[5]))][j]
            e=float(abs(mp.mpf(float(got[j][i]))-true[j])/size) if np.isfinite(got[j][i]) else 9.
            if e>worst[j][0]: worst[j]=(e,p[i],w[i],float(got[j][i]),float(true[j]))
    print(nm); [print("   ",n,*("%.4g"%v for v in t)) for n,t in zip(("value","p","w","pp","pw","ww"),worst)]
