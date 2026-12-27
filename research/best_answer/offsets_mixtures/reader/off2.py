import warnings,numpy as np,surpyval as sp
def say(t,f,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f(**k); q=m.maximum_check(); print(t,"|",m.maximum,m.maximum_gap,"gamma",getattr(m,"gamma",None),m.params,"nll",round(float(m.neg_ll()),6)); print("    ",str(q).replace("\n"," / ")[:900])
        except Exception as e: print(t,"|",type(e).__name__,str(e)[:300])
        for x in w: print("     warned:",str(x.message)[:200])
X=[5.,7,9,14,20]
for D in (sp.Exponential,sp.Gompertz,sp.Rayleigh): say(D.name+" plain",D.fit,x=X,offset=True); say(D.name+" late",D.fit,x=X,tl=[1,2,3,2,1],offset=True)
say("window ends at the first failure",sp.Exponential.fit,x=X,tr=[5,np.inf,np.inf,np.inf,np.inf],offset=True)
say("window ends at the first failure, all",sp.Exponential.fit,x=X,tr=[5,8,10,15,22],offset=True)
say("W left before",sp.Weibull.fit,x=[2.,5,7,9,14,20,25],c=[-1,0,0,0,0,0,0],offset=True)
say("LN left before",sp.LogNormal.fit,x=[2.,5,7,9,14,20,25],c=[-1,0,0,0,0,0,0],offset=True)
