import time,warnings,sys,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression import AdditiveHazardsFitter
class Mine(AdditiveHazardsFitter):
    __module__="mine"
    def hf(self,x,Z,*p): return super().hf(x,Z,*p)+.02*x
    def Hf(self,x,Z,*p): return super().Hf(x,Z,*p)+.01*x**2
r=np.random.default_rng(20461237); Q=np.array([[0.],[1],[0],[1]]); n=14; X=np.round(6*r.weibull(1.5,n)+.1,2); Y=np.round(r.normal(size=(n,1)),2)
for L in (sp.Gamma,sp.Beta):
    s=1 if L is sp.Gamma else 20
    for tag,k in dict(ridge=dict(x=np.array([4.,7,9,12])/s,Z=[[1.],[1],[1],[0]]),n=dict(x=np.array([5.,8])/s,Z=[[0.],[1]],n=[3,4],c=[0,1]),ordinary=dict(x=X/s,Z=Y),one=dict(x=[5./s]*4,Z=Q)).items():
        for w,f in (("user's",Mine("Mine",L)),("ours",sp.AH(L))):
            t=time.time()
            try: a=f.fit(**k).maximum
            except Exception as e: a=type(e).__name__
            print(L.name,tag,w,a,round(time.time()-t,1),flush=True)
