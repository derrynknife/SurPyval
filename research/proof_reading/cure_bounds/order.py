import warnings,numpy as np,surpyval as sp,sys,time; warnings.simplefilter("ignore")
src=open("cprof.py").read().split("if sys.argv[1]")[0]; exec(src)
def fit(j):
    d,x,kw,cv,a=data(*j); return sp.PromotionTimeCure(getattr(sp,d),covariates=cv).fit(x,**kw),a
LV=(.6,.3,.1,.05,.01)
for j,nm in (((0,11),"beta"),((0,13),"beta"),((0,13),"alpha_coef_0"),((0,3),"alpha"),((1,8),"sigma_coef_0"),((1,4),"mu_coef_1")):
    s=time.time(); fresh=[np.ravel(fit(j)[0].param_cb(nm,alpha_ci=a,method="lr")) for a in LV]; M=fit(j)[0]; up=[np.ravel(M.param_cb(nm,alpha_ci=a,method="lr")) for a in LV]; M=fit(j)[0]; dn=[np.ravel(M.param_cb(nm,alpha_ci=a,method="lr")) for a in LV[::-1]][::-1]
    print(j,nm,round(time.time()-s),"s"); [print("  ",a,"fresh",f,"" if np.allclose(f,u,rtol=1e-6) and np.allclose(f,d_,rtol=1e-6) else ("ORDER: small first",u,"wide first",d_)) for a,f,u,d_ in zip(LV,fresh,up,dn)]; sys.stdout.flush()
