"""Share of 1: units of the ages, all failed, latency choices, bootstrap, saved model. python cureend.py HEAD"""
import numpy as np,surpyval as sp,warnings,sys,time,json
np.seterr(all="ignore"); rng=np.random.default_rng(404)
def run(tag,f):
    t=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=f(); r=(m.maximum,m.maximum_gap,np.round(np.array(m.params),5).tolist(),round(-float(m.neg_ll()),6))
        except Exception as e: m=None; r=(type(e).__name__,str(e)[:150])
    print(sys.argv[1],tag,*r,"%.2fs"%(time.time()-t),[str(w.message)[:110] for w in W],flush=True); return m
Z=np.repeat([0.,1.],15)[:,None]; T=10*rng.weibull(1.6,30)*np.exp(.5*Z[:,0]); 
for u in(1e-6,1.,1e6):
    for nm,k in(("W",sp.Weibull),("G",sp.Gamma),("L",sp.LogNormal),("E",sp.Exponential),("O",sp.LogLogistic)):
        run(f"all failed {nm} {u}",lambda:sp.MixtureCure(k).fit(T*u,Z,covariates={k.parameter_names[0]:[0]}))
C=np.full(30,9.); x,c=np.minimum(T,C),(T>C)*1
for u in(1e-6,1.,1e6):
    for nm,k in(("W",sp.Weibull),("G",sp.Gamma),("L",sp.LogNormal),("E",sp.Exponential)):
        run(f"short {nm} {u}",lambda:sp.MixtureCure(k).fit(x*u,Z,c=c,covariates={k.parameter_names[0]:[0]}))
m=run("W",lambda:sp.MixtureCure(sp.Weibull).fit(T,Z,covariates={"alpha":[0]}))
if m is not None:
    for q,f in dict(lr=lambda:m.param_cb("lfp_p",method="lr"),wald=lambda:m.param_cb("lfp_p"),cov=lambda:np.shape(m.covariance()),sf=lambda:m.cb([5.,10.],[[0.],[1.]],on="sf"),boot=lambda:m.param_cb("alpha",method="bootstrap",n_boot=30,seed=1),back=lambda:sp.from_dict(json.loads(json.dumps(m.to_dict()))).maximum).items():
        t=time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: print(sys.argv[1],q,np.round(f(),4).tolist() if q!="back" else f(),"%.1fs"%(time.time()-t),flush=True)
            except Exception as e: print(sys.argv[1],q,type(e).__name__,str(e)[:160],flush=True)
