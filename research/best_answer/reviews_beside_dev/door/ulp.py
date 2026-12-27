"""How far the product can be lower for the last digit of the place, where the fit says verified."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); import sys; sys.argv=["x"]
from high import measure
for e in (1e-9,1e-11,1e-12,1e-13,1e-14,1e-15):
    for l in ("Normal","GumbelLEV","Weibull"):
        x=5*(1+e*(10*np.random.default_rng([1,2]).weibull(1.6,18)+.3)); m=getattr(sp,l).fit(x,how="MPS"); c=0*x.astype(int); n=c+1; a=measure(l,x,c,n,m.params); p=m.params
        b=max(measure(l,x,c,n,[np.nextafter(p[0],s),p[1]*k]) for s in (-1e9,1e9) for k in (.97,.99,1,1.01,1.03)); print(e,l,m.maximum,m.maximum_gap,"a neighbour is higher by",float(b-a) if b>a else 0)
