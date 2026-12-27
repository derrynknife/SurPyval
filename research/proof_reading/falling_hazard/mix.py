"""One window that takes many pieces among many that take one: memory; and windows at the ends: the hazard underflows inside, entry at 0, no end."""
import sys,time,resource,numpy as np,surpyval as sp; from autograd import value_and_grad
from surpyval.univariate.regression import _likelihood as L
n=100000; r=np.random.default_rng(2); lo=r.uniform(50,70,n); hi=lo+r.uniform(1,20,n); lo[:9]=50; hi[:9]=[1e3,1e4,1e6,1e9,1e12,1e20,1e50,1e200,1e300]; Z=np.zeros((n,1)); F=sp.PH(sp.Gompertz); f=lambda v:L.model_log_window(F,lo,hi,Z,v[0],v[1],v[2]).sum(); t=time.time(); v,g=value_and_grad(f)(np.array([-.3,.2,.1])); print("100,000 with nine very wide:",round(time.time()-t,2),"s",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MB",v,g)
got=L.model_log_window(F,lo[:9],hi[:9],Z[:9],-.3,.2,.1); h=lambda x:-.2/.3*np.expm1(-.3*x); print("very wide",got, "exact",-h(50)+np.log(.2/.3)-15)
for a,b,lo_,hi_ in ((5.,1e-300,1.,9.),(80.,1e-200,.1,2.),(300.,1e-250,.01,1.),(1e-9,1e-12,1e-9,1e9)):
    l,u=np.array([lo_]),np.array([hi_]); import warnings
    e=np.log(b/a)+a*lo_+np.log(np.expm1(a*(hi_-lo_))); print("rising",a,b,lo_,hi_,"got",L.model_log_window(F,l,u,Z[:1],a,b,0.)[0],"about",e)
for l,u in ((0.,5.),(0.,1e-12),(0.,1e6)): print("entry 0",l,u,L.model_log_window(F,np.array([l]),np.array([u]),Z[:1],-.3,.2,.1)[0],np.log(-np.expm1(-h(u))))
