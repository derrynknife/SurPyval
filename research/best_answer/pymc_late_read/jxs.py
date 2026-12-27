"""How long numpyro and PyMC's own sampler take on truncated data"""
import sys,time,warnings;warnings.simplefilter("ignore")
import numpy as np,pymc as pm,surpyval as sp
from surpyval.pymc import mixture_log_likelihood
import pytensor,pytensor.tensor as pt
x=[4.,5,5.5,6,7]
a,b=pt.dvector("a"),pt.dvector("b")
t=mixture_log_likelihood(sp.Weibull,x=x,weights=np.array([.4,.6]),alpha=a,beta=b,tl=[1.,2,.5,3,1])
try: print(sys.argv[1],"mixture JAX",pytensor.function([a,b],[t],mode="JAX")(np.array([5.,8]),np.array([2.,3])))
except Exception as e: print(sys.argv[1],"mixture JAX",type(e).__name__,str(e)[:90])
