# the two-peak example of the page, and one group (Theorem 6), and the tied case of Theorem 4
import warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore")
x=np.array([12,10,5,6,9,11,2,4,1,3,8,7.]); z=np.array([-.6,-.5,1.1,.9,.2,0,.3,.3,.5,-1.7,.8,.8]); g=np.repeat(np.arange(6),2)
import inspect; print([k for k in inspect.signature(sp.CoxFrailty.fit).parameters])
L={}
L={}
for t in (1e-9,.05,.2,1.4413,5): L[t]=sp.CoxFrailty.fit(x,z[:,None],groups=g,theta=t).log_likelihood if "theta" in inspect.signature(sp.CoxFrailty.fit).parameters else None
print({t:(None if v is None else round(v-L[1e-9],4)) for t,v in L.items()})
m=sp.CoxFrailty.fit(x,z[:,None],groups=g); print(m.theta,m.maximum,m.maximum_check().status)
for fam in("inverse_gaussian","positive_stable","gamma"):
    for tm in("breslow","efron"):
        xx=np.array([1,1,2,2,3,4,5,5.]); gg=np.array([0,1,0,1,2,2,3,3]); zz=np.array([.1,.9,.3,.2,.8,.4,.5,.1])[:,None]
        try: m=sp.CoxFrailty.fit(xx,zz,c=[0,0,0,1,0,1,0,0],groups=gg,family=fam,tie_method=tm); q=m.maximum_check(); print(fam,tm,m.theta,q.status,m.maximum_exists)
        except Exception as e: print(fam,tm,type(e).__name__,str(e)[:110])
