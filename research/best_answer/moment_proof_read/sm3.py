import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, copy
X=np.array([1.,3.,6.,10.,4.,7.]);Z=np.array([0.,0.,1.,1.,0.,2.])
for how in("MLE","MOM","MPS"):
    m=sp.WeibullAFT.fit(X,Z,how=how); a=m.sf(3.,[[1.]]); m.params=np.asarray(m.params)*1.3; print(how,a,m.sf(3.,[[1.]]),m.dist_params,m.maximum_check().status)
    m=sp.WeibullAFT.fit(X,Z,how=how); m.params[1]*=1.3; print("  in place",m.sf(3.,[[1.]]),m.dist_params,m.maximum_check().status)
    m=sp.WeibullAFT.fit(X,Z,how=how); m.phi_params=np.asarray(m.phi_params)*1.3; print("  phi",m.sf(3.,[[1.]]),m.params,m.maximum_check().status)
# Refits, one-sample MPS words
m=sp.Exponential.fit(X,how="MPS"); print(m.maximum,m.maximum_gap,repr(m)); print(m.maximum_check())
print(sp.Exponential.fit(X,how="MPS",tl=.5).maximum, sp.Rayleigh.fit(X,c=[0,1,0,1,0,0],how="MPS").maximum)
