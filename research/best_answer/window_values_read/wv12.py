# real searches that reach an offset AT the end of what is known: is a value given where the general way has none? every such call beside the old road. seeds first
import sys,warnings,collections,time,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
f=F.ll_far_out; mode=[1]; C=collections.Counter(); ex={}
cls=type(sp.Weibull).__mro__[1]
import surpyval.univariate.parametric.parametric_fitter as PF
g=PF.ParametricFitter._ll_given_windows
F.ll_far_out=lambda *a: f(*a) if mode[0] else None
k=lambda v:"finite" if np.isfinite(v) else "nan" if np.isnan(v) else "+inf" if v>0 else "-inf"
from autograd.tracer import isbox
def spy(self,data,ways,params,hr):
    v=g(self,data,ways,params,hr)
    if isbox(v) or any(isbox(q) for q in params): return v
    mode[0]=0; w=g(self,data,ways,params,hr); mode[0]=1
    a,b=k(v),k(w)
    if a!=b and not(a in("-inf","nan") and b in("-inf","nan")):
        C[self.name,"ll new "+a,"ll old "+b]+=1; ex.setdefault((self.name,a,b),[tuple(map(float,params)),float(v),float(w),cur[0]])
    elif a==b=="finite" and abs(v-w)>1e-6*max(1,abs(w)): C[self.name,"both finite, apart"]+=1; ex.setdefault((self.name,"apart"),[tuple(map(float,params)),float(v),float(w),cur[0]])
    C["compared"]+=1; return v
PF.ParametricFitter._ll_given_windows=spy; cur=[0]
part,P,end=int(sys.argv[1]),int(sys.argv[2]),time.time()+float(sys.argv[3]); s=part; N=0
L=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic")
import signal
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
while time.time()<end:
    r=np.random.default_rng([134,s]); cur[0]=s; nm=L[s%7]; D=getattr(sp,nm); n=int(r.integers(3,8)); pos=nm in("Weibull","LogNormal","LogLogistic")
    y=np.exp(r.normal(1,.5,n)) if pos else r.normal(10,2,n); a,b=np.quantile(y,[0,1]); wd=b-a; c=r.choice([0,0,1,-1,-1],n); kw=dict(c=c,tr=b+.1*wd*r.random())
    if r.random()<.6: kw["tl"]=a-.1*wd*r.random() if not pos else max(a-.1*wd*r.random(),1e-3)
    if pos and r.random()<.7: kw["offset"]=True
    signal.alarm(40)
    try:
        m=D.fit(y,**kw)
        for q in [*m.parameter_names,*(["gamma"] if kw.get("offset") else [])]: m.param_cb(q,method="lr")
        m.quantile_cb([.1,.9],method="lr")
    except Late: C["cut at 40 s"]+=1
    except Exception as e: C["raised",type(e).__name__]+=1
    signal.alarm(0); N+=1; s+=P
print(N,"samples"); [print("  ",a,b) for a,b in C.items()]; [print("  ",a,b) for a,b in ex.items()]
