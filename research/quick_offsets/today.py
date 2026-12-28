"""python today.py OUT [MODEL..]: each case on a fresh model by the version on PYTHONPATH"""
import sys,json,time,warnings,numpy as np,signal,models as Q,cases
import surpyval as sp
from surpyval._likelihood_ratio import search as LR
from surpyval.univariate.parametric import _likelihood_ratio as P,_likelihood_ratio_extended as E
from surpyval.univariate.regression import _likelihood_ratio as G
N=[0]
def count(cls):
    for name in ('full_neg_ll','lean_neg_ll','lean_ll_gradient','neg_ll_gradient'):
        f=cls.__dict__.get(name)
        if f is None: continue
        def g(self,*a,f=f):
            v=f(self,*a); N[0]+=v is not None; return v
        setattr(cls,name,g)
for c in (P.ParametricProblem,E.ExtendedProblem,G.RegionProblem): count(c)
QK=[]
try:
    from surpyval._likelihood_ratio import engine as EN, quick as QU
    o=EN.extreme
    def ex(*a,**k):
        try: r=o(*a,**k); QK.append('used'); return r
        except QU.NotQuick as e: QK.append(("no",str(e)[:60])); raise
    EN.extreme=ex
except ImportError: pass
def call(s,m,what,at,al,bd):
    k=dict(alpha_ci=al,bound=bd,method='lr')
    if what=='param': return m.param_cb(at,**k)
    return {'sf':lambda:m.cb([at],on='sf',**k),'q':lambda:m.quantile_cb(at,**k),'mean':lambda:m.mean_cb(**k)}[what]()
if __name__=='__main__':
    def late(*a): raise TimeoutError
    signal.signal(signal.SIGALRM,late); out=open(sys.argv[1],'a'); only=sys.argv[2:]
    for i,(k,what,at,al,bd) in enumerate(cases.A):
        if only and k not in only: continue
        s=Q.MODELS[k](); m=s.fit(); N[0]=0; QK.clear(); W=[]; signal.alarm(900); t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter('always')
            try: v=np.ravel(call(s,m,what,at,al,bd)).tolist()
            except TimeoutError: v='late'
            except Exception as e: v=type(e).__name__+': '+str(e)[:200]
        signal.alarm(0)
        q=[i,k,what,at,al,bd,v,round(time.time()-t,2),N[0],sorted({str(w.message)[:400] for w in W if issubclass(w.category,(UserWarning,RuntimeWarning))}),s.value(what,at,s.phi(m)),list(QK)]
        out.write(json.dumps(q)+'\n'); out.flush(); print(q[:9],[w[:90] for w in q[9]],flush=True)
