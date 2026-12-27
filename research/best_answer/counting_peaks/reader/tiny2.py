from tiny_k_base import base,f,brentq
from count_all import *
for d in (1e-6,1e-5):
    e=brentq(lambda t:f(t)+d,.01,.5,xtol=1e-15); x=np.exp(-np.append(base,e))
    cu=oc.curve_of(sp.Weibull,sp.SurpyvalData(x=x,tr=1.0)); own=Own(cu.opens,cu.start,cu.end,cu.closes,cu.exact,cu.n)
    pk=oc.every_peak(cu); b0=oc.member_at(cu,pk[0].params)[0]
    h=1e-7; print(d,b0,own.best(np.array([b0-h,b0,b0+h])), "bend",np.diff(own.best(np.array([b0-h,b0+h]))[1])/(2*h))
    print(cc.count(cu,[b0],200_000_000))
