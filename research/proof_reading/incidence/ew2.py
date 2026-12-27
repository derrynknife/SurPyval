"""ExpoWeibulls with powers from 0.02 to 50 beside others: do they add up; and one side against 30 digits."""
import sys; sys.path.append(sys.argv[1])
import warnings,numpy as np,surpyval as sp,mpmath as mp; mp.mp.dps=30; from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR
r=np.random.default_rng(20461404); R=[]
for i in range(300):
    b=10**r.uniform(-3.3,.3); mu=10**r.uniform(-1.7,1.7); a=10**r.uniform(-1,2); s=10**r.uniform(-3.3,0); c,d=10**r.uniform(-1,2),s; t=float(r.choice([1e-200,1e-30,.5,3.,1e300,np.inf])); p=PCR.from_fitted({"X":sp.ExpoWeibull.from_params([a,b,mu]),"D":sp.Weibull.from_params([c,d])})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); x,y,f=float(p.cif(t,"X")),float(p.cif(t,"D")),float(p.ff(t))
    ref=np.nan
    if i<120:
        # over v, the log hazard of D: its density times the survival of X
        L=lambda v:mp.log(c)+v/d; SX=lambda y0:1-(-mp.expm1(-mp.exp(b*(y0-mp.log(a)))))**mu; top=mp.mpf(5) if t==np.inf else min(mp.mpf(5),d*(mp.log(mp.mpf(t))-mp.log(c)))
        q={mp.mpf(-70),top,*[mp.mpf(k) for k in range(-65,5,5)],*[d*(mp.log(a)-mp.log(c)+mp.mpf(k)/b) for k in (-300,-200,-100,-60,-30,-15,-8,-4,-2,-1,0,1,2,3,4,5)]}; q=sorted(v for v in q if -70<=v<=top); ref=float(mp.quad(lambda v:mp.exp(v-mp.exp(v))*SX(L(v)),q)) if len(q)>1 else np.nan
    R.append((b,mu,s,t,abs((x+y)/f-1) if f>0 else 0,abs(y/ref-1) if ref>1e-20 else 0,len(w),f))
R=np.array(R); print("sum off over 1e-10:",np.sum(R[:,4]>1e-10),"against 30 digits over 1e-10:",np.sum(R[:,5]>1e-10),"warned",int(np.sum(R[:,6]>0)))
for k in np.argsort(-np.maximum(R[:,4],R[:,5]))[:7]: print("shape %.4g mu %.4g other %.4g age %.3g: sum %.1e ref %.1e warned %d ff %.2e"%tuple(R[k]))
