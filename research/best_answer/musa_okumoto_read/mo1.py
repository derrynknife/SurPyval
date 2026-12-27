# seeds 0-399 fixed first: covariance of each fit beside the written out one
import warnings; warnings.simplefilter("ignore")
import sys; import numpy as np, surpyval as sp, pickle
from surpyval.recurrent import MusaOkumoto, ProportionalIntensityNHPP as P
import importlib.util
sp_=importlib.util.spec_from_file_location("t",sys.argv[1]+"/surpyval/tests/recurrent/test_software_growth.py"); T=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(T)
out={}
for s in range(400):
    r=np.random.default_rng([91,s]); k=int(r.integers(1,5)); unit=10**r.uniform(-3,5); th=10**r.uniform(-4,0); x=[];i=[];c=[];z=[]
    for j in range(k):
        Tm=10*r.uniform(.5,1.5); m=r.poisson(np.log1p(1.5*th*Tm)/th); u=np.sort(r.uniform(0,np.log1p(1.5*th*Tm)/th,m)); t=np.expm1(u*th)/(1.5*th); x+=[*(t*unit),Tm*unit]; i+=[j]*(m+1); c+=[0]*m+[1]; z+=[j%2]*(m+1)
    for cov in((False,True) if k>1 else (False,)):
        try:
            if cov: m=P.fit(x,np.array(z)[:,None],i=i,c=c,baseline=MusaOkumoto); b=m.coeffs[0]
            else: m=MusaOkumoto.fit(x,i=i,c=c); b=0.
            C=np.asarray(m.covariance()); E=T._musa_okumoto_covariance(x,c,m.params[:2],z if cov else None,b)
            q=float(np.max(np.abs(C/E-1))) if np.isfinite(C).all() else np.nan
            out[s,cov]=(np.asarray(m.params).tolist(),float(m.neg_ll() if callable(m.neg_ll) else m.neg_ll),str(m.maximum),q,float(m.params[1]/np.sqrt(abs(E[1,1]))),bool((np.diag(E)>0).all()))
        except Exception as e: out[s,cov]=repr(e)[:90]
pickle.dump(out,open(sys.argv[2],"wb"))
