"""Threads, memory, a law and a regression of the user's own, and long data"""
import warnings,time,threading,resource,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
r=np.random.default_rng(1); asked=[]
class Odd(type(sp.Weibull)):
    """the user's law: takes one parameter vector and one row of times only"""
    def _one(self,x,p):
        for q in p: assert np.ndim(q)==0 or np.size(q)==1, "asked at many"
        assert np.ndim(x)<=1,"asked at many"; asked.append(1)
    def log_df(self,x,*p): self._one(x,p); return super().log_df(x,*p)
    def log_sf(self,x,*p): self._one(x,p); return super().log_sf(x,*p)
    def Hf(self,x,*p): self._one(x,p[:1]); return super().Hf(x,*p)
odd=Odd.__new__(Odd); odd.__dict__.update(sp.Weibull.__dict__); x=5*r.weibull(1.5,12); c=(r.uniform(size=12)<.3).astype(int)
A,B=odd.fit(x,c),sp.Weibull.fit(x,c); print("own law",A.param_cb("beta",method="lr"),B.param_cb("beta",method="lr"),len(asked))
Odd.__module__="surpyval.univariate.parametric.distributions.weibull"; 
# an own law without a class of its own: Distribution / from functions
F=[sp.Weibull,sp.Gamma,sp.ExpoWeibull,sp.LogNormal]; D=[(d,5*r.weibull(1.5,30)) for d in F for _ in range(3)]
def job(d,x):
    try: return job_(d,x)
    except Exception as e: return repr(e)[:90]
job_=lambda d,x:d.fit(x).param_cb(d.parameter_names[0],method="lr").tolist()+np.ravel(d.fit(x).cb([4.],on="hf",method="lr")).tolist()
one=[job(*q) for q in D]; two=[None]*len(D)
def go(k): two[k]=job(*D[k])
T=[threading.Thread(target=go,args=(k,)) for k in range(len(D))]; [t.start() for t in T]; [t.join() for t in T]; print("threads, own model each: same",one==two)
XX=5*r.gamma(2.,1.,60); M=sp.ExpoWeibull.fit(XX); ref=[np.ravel(sp.ExpoWeibull.fit(XX).cb([v],method="lr")).tolist() for v in np.linspace(1,9,8)]; got=[None]*8; er=[]
def g(k,v):
    try: got[k]=np.ravel(M.cb([v],method="lr")).tolist()
    except Exception as e: er.append(repr(e))
T=[threading.Thread(target=g,args=(k,v)) for k,v in enumerate(np.linspace(1,9,8))]; [t.start() for t in T]; [t.join() for t in T]; print("one model, 8 threads: largest move",np.nanmax(abs(np.array(got)-ref)) if not er else er)
for n in (2000,9000,20000,60000):
    x=5*r.gamma(2.,1.,n)
    for d in (sp.ExpoWeibull,sp.Gamma):
        m=d.fit(x); b=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; t=time.time(); v=m.param_cb(d.parameter_names[1],method="lr"); print(n,d.name,v,"%.1f s"%(time.time()-t),"grew MB",(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-b)//1024,flush=True)
    if n<=20000:
        Z=r.normal(size=(n,2)); m=sp.AFT(sp.Gamma).fit(x,Z); t=time.time(); print("  AFT",m.param_cb(m.parameter_names[-1],method="lr"),"%.1f s"%(time.time()-t),"max MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
