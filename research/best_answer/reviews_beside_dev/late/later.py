import numpy as np,warnings,surpyval as sp,json,inspect
X0=1+np.array([.05,.1,.1,.2,.3,.5,1,3,20,60]); r=np.random.default_rng(9005)
u=r.gamma(1,1,4000); u=u[r.random(4000)<np.exp(-2*.5*u)][:12]; g2=np.repeat(np.arange(12),2); x2=.5+r.exponential(1,24)/u[g2]
z=(np.arange(24)%2)[:,None]+100.
def run(nm,f):
    np.random.seed(1)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=f(); v=np.array2string(np.ravel(np.asarray(v,float)),precision=6) if not isinstance(v,str) else v
        except Exception as e: v="!"+type(e).__name__+" "+str(e)[:90]
    print(nm,v.replace("\n","")[:170],"| W",sorted({str(w.message)[:60] for w in W}),len(W),flush=True)
M={"ran off":lambda:sp.ExponentialFrailty.fit(X0,groups=np.arange(10),tl=1.),"ordinary":lambda:sp.ExponentialFrailty.fit(x2,groups=g2,tl=.5),"CR off":lambda:sp.CompetingRisksFrailty.fit(X0,None,["a","b"]*5,groups=np.arange(10),tl=1.,distribution=sp.Exponential),"Z far":lambda:sp.WeibullFrailty.fit(x2,z,groups=g2,tl=.5),"pen":lambda:sp.ExponentialFrailty.fit(x2,z,groups=g2,tl=.5,penalizer=.1),"late but one":lambda:sp.ExponentialFrailty.fit(X0,groups=np.arange(10),tl=np.r_[0.,np.full(9,1.)])}
for k,f in M.items():
    with warnings.catch_warnings(record=True) as W0:
        warnings.simplefilter("always")
        try: m=f()
        except Exception as e: print(k,"!",e); continue
    print("##",k,m.params,m.maximum,[str(w.message)[:60] for w in W0])
    C={"cov":lambda:m.covariance(),"se":lambda:m.standard_errors(),"theta wald":lambda:m.param_cb("theta"),"theta lr":lambda:m.param_cb("theta",method="lr"),"theta boot":lambda:m.param_cb("theta",method="bootstrap",n_boot=60,seed=3) ,"aic":lambda:m.aic(),"sf":lambda:m.sf([1.5,3.],[100.]) if k in("Z far","pen") else m.sf([1.5,3.]),"sf_cb":lambda:m.sf_cb([1.5,3.]) if hasattr(m,"sf_cb") else m.cb([1.5,3.],on="sf"),"sf boot":lambda:m.cb([1.5,3.],on="sf",method="bootstrap",seed=3),"frailties":lambda:m.frailties(),"summary":lambda:m.summary().to_string(),"repr":lambda:str(m).replace("\n","/")[-160:],"load":lambda:type(m).from_dict(json.loads(json.dumps(m.to_dict()))).maximum,"test":lambda:list(m.frailty_test().values())[0] if hasattr(m,"frailty_test") else "-"}
    for n,q in C.items(): run("  "+n,q)
