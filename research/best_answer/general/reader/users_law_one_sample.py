import warnings; warnings.simplefilter("ignore")
import autograd.numpy as anp, numpy as np
import surpyval as sp
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.tests.utils.test_maximum_check import Halved
from surpyval.utils.maximum_check import options_of
from surpyval.utils.aliases import is_own
H=Halved("Weibull")
r=np.random.default_rng(11); x=np.round(r.weibull(2,14)*10+2,3); c=np.zeros(14,int); c[-3:]=1
def show(name,f):
    try:
        m=f()
        try: k=m.maximum_check(); k=(k.status,k.why[:110],k.theorem[:60])
        except Exception as e: k=repr(e)[:150]
        print(name,"|",m.maximum,"|",m.maximum_exists,"|",options_of(m),"|",k)
    except Exception as e: print(name,"| RAISES",type(e).__name__,str(e)[:230])
one=dict(x=[5,8,9,20],c=[0,-1,-1,-1])
for D,n in ((sp.Weibull,"own"),(H,"halved")):
    print("-----",n)
    show("plain",lambda:D.fit(x,c=c)); show("offset",lambda:D.fit(x,c=c,offset=True)); show("lfp",lambda:D.fit(x,c=c,lfp=True))
    show("zi",lambda:D.fit(np.r_[0,x],c=np.r_[0,c],zi=True)); show("fixed",lambda:D.fit(x,c=c,fixed={"beta":2.}))
    show("offset one",lambda:D.fit(offset=True,**one)); show("offset 2",lambda:D.fit([5,5,8,9],c=[0,0,1,1],offset=True))
    show("intervals",lambda:D.fit([[1,3],[3,5]],c=[2,2]))
    show("trunc",lambda:D.fit(x,c=c,tl=x*.8)); show("MPS",lambda:D.fit(x,how="MPS")); show("MSE",lambda:D.fit(x,how="MSE")); show("MOM",lambda:D.fit(x,how="MOM"))
    show("mix",lambda:sp.MixtureModel.fit(x,c=c,dist=D,m=2))
    show("allcens",lambda:D.fit([5,6,7],c=[1,1,1])); show("allleft",lambda:D.fit([5,6,7],c=[-1,-1,-1])); show("same",lambda:D.fit([5,5,5]))
    show("same lfp",lambda:D.fit([5,5,5,9],c=[0,0,0,1],lfp=True))
    show("Discretize",lambda:sp.Discretize(D).fit([1,2,2,3,4,5]))
    Z=(np.arange(14)%2)[:,None]
    show("PH",lambda:sp.PH(D).fit(x,Z=Z,c=c)); show("AFT",lambda:sp.AFT(D).fit(x,Z=Z,c=c))
