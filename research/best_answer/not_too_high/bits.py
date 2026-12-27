# 320 fits, seeds 0-319 fixed first: parameters and likelihood to the last bit
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle
D=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Gompertz,sp.Exponential,sp.Normal,sp.Gumbel,sp.Logistic]
out={}
for seed in range(320):
    r=np.random.default_rng(seed); n=int(r.choice([8,30,100])); d=D[seed%8]; k=[sp.PH,sp.PO][(seed//8)%2]; kind=(seed//16)%4
    Z=np.c_[r.integers(0,2,n),r.normal(size=n)][:, :1+seed%2]
    x=10*r.weibull(1.5,n)*np.exp(-.5*Z[:,0])+.01; kw={}
    if kind==0: kw=dict(c=(r.random(n)<.3).astype(int))
    if kind==1: c=(x>9).astype(int); x=np.minimum(x,9); kw=dict(c=c)
    if kind==2: tl=x*r.random(n)*.8; kw=dict(tl=tl)
    if kind==3: x=np.c_[np.floor(x),np.floor(x)+1]
    try: m=k(d).fit(x,Z=Z,**kw); v=(np.asarray(m.params).tolist(),float(m.neg_ll()),str(getattr(m,"maximum_exists",None)))
    except Exception as e: v=repr(e)[:150]
    out[seed]=v
pickle.dump(out,open(sys.argv[1],"wb")); print(len(out),sum(isinstance(v,str) for v in out.values()))
