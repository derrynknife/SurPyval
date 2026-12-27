"""ExpoWeibull causes beside others: do the causes add up, as the code is and with log1p in the scale."""
import sys,warnings,numpy as np,surpyval as sp; from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR,_early_ages as A
old=A._scales
def mended(power):
    out=old(power)
    if power!=1: out[0]=(lambda H:np.log(-np.log1p(-np.exp(np.log(-np.expm1(-H))/power))),lambda y:-np.log1p(-np.exp(power*np.log(-np.expm1(-np.exp(y))))))
    return out
r=np.random.default_rng(20461403); R=[]
for i in range(300):
    b=10**r.uniform(-3.3,-1); mu=10**r.uniform(-.7,.7); a=10**r.uniform(-1,2); X=sp.ExpoWeibull.from_params([a,b,mu]); s=b*mu*10**r.uniform(-.7,.7); D=[sp.Weibull,sp.LogLogistic][i%2].from_params([10**r.uniform(-1,2),s]); p=PCR.from_fitted({"X":X,"D":D}); q=[]
    for f in (old,mended):
        A._scales=f
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); q+=[abs((p.cif(3.,"X")+p.cif(3.,"D"))/p.ff(3.)-1),any("incidence" in str(v.message) or "accuracy" in str(v.message) for v in w)]
    R.append((b,mu,s,*q))
R=np.array(R,float); print("off by over 1e-9: as it is",np.sum(R[:,3]>1e-9),"silent",np.sum((R[:,3]>1e-9)&(R[:,4]==0)),"worst",R[:,3].max(),"worst silent",R[R[:,4]==0,3].max(),"| with log1p",np.sum(R[:,5]>1e-9),"worst",R[:,5].max())
for k in np.argsort(-R[:,3])[:6]: print("shape %.4g mu %.3g other's shape %.4g: off %.1e warned %d | log1p %.1e"%tuple(R[k,:6]))
for k in np.argsort(-R[:,5])[:3]: print("left: shape %.4g mu %.3g other's %.4g: %.1e %d | %.1e"%tuple(R[k,:6]))
