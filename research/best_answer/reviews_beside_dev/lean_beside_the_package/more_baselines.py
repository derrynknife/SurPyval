"""additive_distributional.rst, "More baselines": the nine formulas of Further.member, written out from the Lean file and
integrated with mpmath, beside H and h of the package; and the log-likelihood of the package along the page's paths."""
import numpy as np, mpmath as mp, surpyval as sp, inspect
rng = np.random.default_rng(7); mp.mp.dps = 25
from scipy.special import log_ndtr
S = {
 "Gamma": lambda x,a,b: mp.gammainc(a,b*x)/mp.gamma(a),
 "Beta": lambda x,a,b: mp.quad(lambda u:u**(a-1)*(1-u)**(b-1),[x,(1+x)/2,1])/mp.beta(a,b),
 "BirnbaumSaunders": lambda x,a,b: mp.ncdf(-(mp.sqrt(x/b)-mp.sqrt(b/x))/a),
 "InverseGaussian": lambda x,m,l: mp.quad(lambda u:mp.exp(-l*(u-m)**2/(2*m*m*u))*u**mp.mpf(-1.5),[x,x+1,x+4,x+20,mp.inf])/mp.quad(lambda u:mp.exp(-l*(u-m)**2/(2*m*m*u))*u**mp.mpf(-1.5),[0,m/2,m,2*m,6*m,mp.inf]),
 "Gompertz": lambda x,a,b: mp.exp(-(b/a*(mp.exp(a*x)-1))),
 "GumbelLEV": lambda x,m,s: 1-mp.exp(-mp.exp(-((x-m)/s))),
 "ExpoWeibull": lambda x,a,b,m: 1-(1-mp.exp(-(x/a)**b))**m,
 "GeneralizedGamma": lambda x,m,s,Q: mp.gammainc(Q**-2,Q**-2*mp.exp(Q*(mp.log(x)-m)/s))/mp.gamma(Q**-2),
}
def gf(x,m,s,Q,P):
    d=mp.sqrt(Q*Q+2*P); s1=2/(Q*Q+2*P+Q*d); s2=2/(Q*Q+2*P-Q*d); e=s1*mp.exp(d*(mp.log(x)-m)/s)
    return 1-mp.betainc(s1,s2,0,e/(e+s2),regularized=True)
S["GeneralizedF"]=gf
for name,f in S.items():
    D=getattr(sp,name); order=D.parameter_names
    k=len(order); w=0.; wh=0.
    for _ in range(12):
        p=list(rng.uniform(.6,2.2,k)); x=float(rng.uniform(.1,.9) if name=="Beta" else rng.uniform(.3,2.5))
        P=[mp.mpf(v) for v in p]
        H=-mp.log(f(mp.mpf(x),*P)); got=float(D.Hf(np.array([x]),*p)[0]); w=max(w,abs(got-float(H))/max(1e-3,float(H)))
        h=-mp.diff(lambda t:mp.log(f(t,*P)),mp.mpf(x)); wh=max(wh,abs(float(D.hf(np.array([x]),*p)[0])-float(h))/max(1e-3,float(h)))
    print(f"{name:18s}",order,f"H {w:.1e}  h {wh:.1e}")
