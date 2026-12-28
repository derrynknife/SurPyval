import sys,time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression.additive_hazards._linear_region import LinearRegion as L
import surpyval.univariate.regression.additive_hazards._linear_region as mod
MEND=len(sys.argv)>1
C=[0,0.]
if hasattr(L,"_along_limits"):
    o=L._along_limits
    def al(self,v):
        r=o(self,v)
        if r is not None:
            a=self.log_likelihood(r)[0]; w=self.estimate.copy(); L.o(self); g=self.log_likelihood(self.estimate[self.free])[0]-a; self.estimate[:]=w; C[1]=max(C[1],g)
            if MEND and g>1e-9: C[0]+=1; return None
        return r
    L.o=L.settle; L._along_limits=al
for k in range(8):
    r=np.random.default_rng([20261228,2522,k]); n=int(r.integers(8,30)); Z=r.uniform(.2,2,n)[:,None]; x=r.exponential(1/(Z[:,0]*.1)); e=np.quantile(x,.8); c=(x>e)*1; x=np.minimum(x,e)
    M=(sp.WeibullAH if k%2 else sp.AH(sp.Gompertz)).fit(x,Z=Z,c=c); C[:]=[0,0.]
    for q in M.parameter_names[:2]:
        s=time.time(); v=M.param_cb(q,alpha_ci=.1,method="lr"); print(k,q,v,M.params.round(5),round(time.time()-s,2),"s; quick too low by",C,flush=True)
