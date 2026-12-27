"""WeibullPH with limits on its coefficients: boxes with the peak inside, on and outside."""
import numpy as np,surpyval as sp,warnings
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi as L
for s in range(72):
    r=np.random.default_rng([9820,s]); n=[12,40][s%2]; p=1+s%2; Z=r.normal(size=(n,p))+[0,0,50][s%3]; x=10*r.weibull(1.6,n)*np.exp(-(Z-Z.mean(0))@np.full(p,.5)); c=(r.random(n)<.3)*1; c[0]=0
    lim=[(0,None),(None,0),(-.2,.2),(None,None),(-5,5),(.3,.9)][s//3%6]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=sp.ProportionalHazardsFitter("limited",sp.Weibull,L.phi,"mine",phi_bounds=lambda Z:(lim,)*Z.shape[1],phi_param_map=lambda Z:{f"b{i}":i for i in range(Z.shape[1])},phi_init=lambda Z:np.full(Z.shape[1],.1)).fit(x,Z=Z,c=c)
            o=(float(np.round(-m.neg_ll(),6)),m.maximum,np.round(m.params[1:],3).tolist(),np.round(m.standard_errors()[1:],3).tolist()); d=getattr(m,"optimizer",None)
        except Exception as e: o=(type(e).__name__,str(e)[:160]); d=None
    print(s,lim,o,[str(q.message)[:100] for q in w]); import sys; print("solved",s,lim,d,file=sys.stderr)
