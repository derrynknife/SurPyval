import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); x=np.array([2,3,4,5,5.5,6,7,9,12,20,8,15.]); c=np.r_[np.zeros(10,int),1,1]
for D in(sp.ExpoWeibull,sp.GeneralizedGamma):
    for l,k in(("tl=0",dict(tl=0)),("none",{})): m=D.fit(x,c=c,**k); print(D.name,"plain",l,m.maximum,m.params)
    for l,k in(("solved",dict(solve=True)),("plain",{})):
        m=D.fit(x,c=c,**k); o=[]
        for f in(lambda:m.cb([4.,15.],method="lr"),lambda:m.param_cb(m.param_names[0] if hasattr(m,"param_names") else ("mu"),method="lr"),lambda:m.cb([4.]),lambda:m.maximum_check(),lambda:m.fitting_info,lambda:m.covariance()):
            t=time.time()
            try: f(); o.append(round(time.time()-t,1))
            except Exception as e: o.append(type(e).__name__)
        print(D.name,l,"lr cb, param lr, wald, check, info, cov:",o,flush=True)
