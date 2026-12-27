"""The same fits on a merge and on both of its parents: run with PYTHONPATH
at each tree, then compare the lines. Seeds 0..N fixed before any run."""
import sys, json, warnings, time
import numpy as np, surpyval as sp
warnings.simplefilter("ignore")
def show(tag, f):
    t=time.time()
    try:
        m=f(); L=m.neg_ll() if callable(getattr(m,"neg_ll",None)) else getattr(m,"_neg_ll",None)
        p=np.ravel(np.concatenate([np.ravel(q.params) for q in m.models.values()])) if isinstance(getattr(m,"models",None),dict) else np.ravel(getattr(m,"params",[]))
        r=[str(getattr(m,"maximum",None)), None if L is None else float(L), [float(v) for v in p]]
    except Exception as e:
        r=[type(e).__name__, None, str(e)[:160]]
    print(json.dumps([tag,*r,round(time.time()-t,2)]),flush=True)
D={"W":sp.Weibull,"LN":sp.LogNormal,"G":sp.Gamma,"LL":sp.LogLogistic,"E":sp.Exponential}
def data(s,kind):
    r=np.random.default_rng(s); n=int(r.integers(6,60))
    a=10*r.weibull(r.uniform(.5,3),n); b=14*r.weibull(r.uniform(.5,3),n)
    x=np.minimum(a,b); e=np.where(a<b,"a","b").astype(object)
    g=np.array([0,3,6,10,15,25,1e9]) if kind!="one" else np.array([0,8.,1e9])
    i=np.searchsorted(g,x)-1; lo,hi=g[i],g[i+1]
    c=np.full(n,2); X=np.column_stack([lo,hi]); 
    run=hi>1e8; c[run]=1; X[run,1]=X[run,0]; e[run]=None
    if kind=="mixed":
        k=(r.random(n)<.5)&~run; c[k]=0; X[k]=x[k][:,None]
    left=(c==2)&(X[:,0]==0); c[left]=-1; X[left,0]=X[left,1]
    return X,c,e
part=int(sys.argv[1])
for s in range(160):
    if s%4!=part: continue
    for kind in ("grid","mixed","one"):
        X,c,e=data(s,kind); 
        for d in (["W","LN","LL","G","E"][s%5],["LN","W"][s%2]):
            show(f"{s} {kind} {d}",lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,dist=D[d]))
