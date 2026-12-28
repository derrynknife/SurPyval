import sys,time,pickle,warnings,importlib.util,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__)
sp_=importlib.util.spec_from_file_location("T","../pda/surpyval/tests/bayes/test_panel_draws_together.py"); T=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(T)
from surpyval.multistate import ParametricPanelMultiState as P,ParametricPanelMultiStateRegression as R
O={}
B=sp.prior.between
def pri(l,Z):
    n=getattr(l,"name",""); q={"failure_rate":B(.02,1.)} if "xponential" in str(n) else {"mu":sp.Normal.from_params([1.5,.7]),"sigma":B(.3,2)} if "LogNormal" in str(n) else {"alpha":B(1,40),"beta":B(.6,3)}
    if Z: q["z0"]=sp.Normal.from_params([0.,.5])
    return q
for k,(Z,tr,laws,timed,n) in enumerate([(0,T.ONE_WAY,[sp.Weibull,sp.Exponential,sp.LogNormal],True,40),(0,T.BACK,[sp.Exponential]*4,False,60),(1,T.ONE_WAY,[sp.WeibullPH,sp.ExponentialPH,sp.ExponentialPH],True,40),(1,T.BACK,[sp.ExponentialPH]*4,False,40),(0,T.ONE_WAY,[sp.Weibull]*3,False,150)]):
    d=T.visits(tr,50+k,units=n,Z=bool(Z),timed=timed); t=time.time()
    try:
        m=(R if Z else P).fit_bayes(**d,**{"model" if Z else "dist":dict(zip(tr,laws))},priors={p:pri(l,Z) for p,l in zip(tr,laws)}); t=time.time()-t; row=([1.],) if Z else ()
        O[k]=(m.method,np.array(m.params,float),np.asarray(m.diagnostics.get("mode"),float),np.array(m.occupancy([1.,4.],*row,"worn")),np.array(m.occupancy_cri([1.,4.],*row,"worn")),m.diagnostics.get("pareto_k"))
    except Exception as e: t=time.time()-t; O[k]=type(e).__name__+str(e)[:100]
    print(k,"%.1f s"%t,O[k] if isinstance(O[k],str) else O[k][0],flush=True)
pickle.dump(O,open(sys.argv[1],"wb"))
