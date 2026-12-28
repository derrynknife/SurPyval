import numpy as np,surpyval as sp,warnings,json,sys; print(sp.__file__); I=np.inf
def go(l,f):
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:170]
    print("-",l,"|",np.round(v,6).tolist() if isinstance(v,np.ndarray) else v,"|",sorted({str(z.message)[:70] for z in Q if "effective" not in str(z.message)}))
F=sp.Uniform.fit
def s(m): return m.optimizer,str(m.maximum),m.params.tolist(),round(float(m.lfp_p),9),round(float(m.neg_ll()),9),m.maximum_gap
x=[3.,5,9]; W=[1.,2,1]; L=dict(x=[3.,5,9,6,12],c=[0,0,0,1,1],lfp=True)
go("weight 0",lambda:s(F(x,w=[0,1,1]))); go("tiny weight",lambda:s(F([3.,5,9,12],c=[0,0,0,1],w=[1,1,1,1e-17],lfp=True))); go("huge",lambda:s(F([3.,5,9,12],c=[0,0,0,1],w=[1,1,1,1e17],lfp=True)))
go("one failure age w",lambda:s(F([5.,5],w=[1,2]))); go("one failure, a held",lambda:s(F([5.,5],w=[1,2],fixed={"a":2.}))); go("one failure lfp",lambda:s(F([5.,9],c=[0,1],lfp=True))); go("a held on the first",lambda:s(F(x,fixed={"a":3.}))); go("a inside",lambda:s(F(x,fixed={"a":4.}))); go("a inside lfp",lambda:s(F(fixed={"a":4.},**L)))
go("lfp_p held",lambda:s(F(fixed={"lfp_p":.5},**L))); go("both held lfp",lambda:s(F(fixed={"a":2.,"b":10.},**L))); go("held b under running",lambda:s(F(fixed={"b":13.},**L)))
go("tr at the failure",lambda:s(F([3.,5,9],tr=[3.,9,10],w=W))); go("tr at the first, just",lambda:s(F([3.,5,9],tr=[3.0000001,9,10],w=W)))
go("offset",lambda:s(F(x,offset=True))); go("zi",lambda:s(F([0,0,3.,5,9],zi=True))); go("zi lfp",lambda:s(F([0,0,3.,5,9,12],c=[0]*5+[1],zi=True,lfp=True))); go("interval lfp",lambda:s(F([[3,3],[4,6],[9,9.]],c=[0,2,0],lfp=True)))
go("running in a window",lambda:s(F([3.,5,9,6],c=[0,0,0,1],tr=[I,I,I,12],lfp=True)))
for l,k in(("weights",dict(x=x,w=W)),("a held",dict(x=x,fixed={"a":2.})),("lfp",L),("lfp w",dict(w=[1,2,1,1,2],**L)),("lfp held",dict(fixed={"a":2.},**L))):
    try: 
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); m=F(**k)
    except Exception as e: print(l,e); continue
    go(l+": covariance",m.covariance); go(l+": cb wald",lambda:m.cb([5.])); go(l+": cb lr",lambda:m.cb([5.],method="lr")); go(l+": b lr",lambda:m.param_cb("b",method="lr")); go(l+": a lr",lambda:m.param_cb("a",method="lr"))
    if "lfp" in l: go(l+": p lr",lambda:m.param_cb("lfp_p",method="lr"))
    go(l+": boot",lambda:m.param_cb("b",method="bootstrap",n_boot=100,random_state=1)); go(l+": check",lambda:(m.maximum_check().status,m.maximum_check().theorem,m.maximum_exists))
    go(l+": saved",lambda:s(sp.from_dict(json.loads(json.dumps(m.to_dict()))))); go(l+": aic",lambda:(round(m.aic(),6),round(m.bic(),6))); go(l+": rescaled",lambda:m.rescale_time(2.).params); go(l+": repr",lambda:repr(m).replace("\n"," / ")[:300]); go(l+": info",lambda:(sorted(m.fitting_info),str(getattr(m,"res",None))[:20])); go(l+": qf mean",lambda:(m.qf(.3),m.mean() if "lfp" not in l else "",m.sf(5.)))
    go(l+": solution",lambda:str(m.solution)[:200].replace("\n"," / "))
class U(type(sp.Uniform)):
    def log_sf(self,z,a,b): return 2*super().log_sf(z,a,b)
    def log_df(self,z,a,b): return np.log(2)+super().log_df(z,a,b)+super().log_sf(z,a,b)
    def df(self,z,a,b): return np.exp(self.log_df(z,a,b))
    def sf(self,z,a,b): return np.exp(self.log_sf(z,a,b))
    def hf(self,z,a,b): return 2*super().hf(z,a,b)
go("a user's law w",lambda:s(U("U").fit(x,w=W))); go("a user's law",lambda:s(U("U").fit(x))); go("fit_best",lambda:str(sp.fit_best(x+[4.,6,7],dist=[sp.Uniform,sp.Weibull]) if False else ""))
