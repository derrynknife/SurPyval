import mpmath as mp,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import direct_moments_and_spacings as d
print("loglogistic",d.loglogistic_moments(10.0,.25)[0]); f=lambda b:(mp.pi/b*2/mp.sin(2*mp.pi/b))/(mp.pi/b/mp.sin(mp.pi/b))**2-mp.mpf(1.25); b=mp.findroot(f,4.); print("true",b,10*mp.sin(mp.pi/b)/(mp.pi/b))
print("spacings",d.solve_spacings(sp.Weibull,[3.,5.,8.,13.],[0,0,0,1],[1,1,1,2]).params)
