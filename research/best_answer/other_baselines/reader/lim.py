"""Fits with wide limits of the user's own.  python lim.py OUT; JSON a line.
kinds: ordinary (peak inside), separated (group never fails / fails first; no
peak inside but the limit far away), collapse (each group at one age), heavy counts, two peaks."""
import sys,json,warnings,numpy as np,autograd.numpy as anp,surpyval as sp
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
def ratio(Z,*params): return anp.exp(anp.dot(Z,anp.array(params)))
def cubic(Z,*params): return anp.exp(anp.dot(Z,anp.array([v**3/3-v for v in params])))
out=open(sys.argv[1],"w")
def fit(dist,phi,lim,x,Z,c,n,start=0.1):
    f=sp.ProportionalHazardsFitter("limited",dist,phi,"mine",phi_bounds=lambda Z:((-lim,lim),)*Z.shape[1],phi_param_map=lambda Z:{f"beta_{i}":i for i in range(Z.shape[1])},phi_init=lambda Z:np.full(Z.shape[1],start))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(x,Z=Z,c=c,n=n); return [m.maximum,float(m.neg_ll()),[float(v) for v in m.params],[str(v.message)[:70] for v in w]]
        except Exception as e: return [type(e).__name__,None,None,[str(e)[:110]]]
for seed in range(260):
    r=np.random.default_rng([seed,95]); kind=("ordinary","ordinary","separated","collapse","heavy separated","two peaks")[seed%6] if seed<240 else "heavy"
    D=("Weibull","Exponential","LogNormal","Gumbel")[int(r.integers(0,4))]; N=int(r.integers(8,60)); size=10.**r.integers(-3,4); p=1 if kind!="ordinary" else int(r.integers(1,3))
    z=(r.random((N,p))<.5)*1. if r.random()<.5 else np.round(r.normal(size=(N,p)),1); 
    if kind in("separated","collapse","heavy separated"): z=(np.arange(N)%2)[:,None]*1.
    x=np.round(10*r.weibull(1.5,N)*np.exp(-.5*z.sum(1)),2)+.1; c=(r.random(N)<.25)*1; n=None
    if "separated" in kind: c=np.where(z[:,0]==1,1,c); c[0]=0
    if kind=="collapse": x=np.where(z[:,0]==1,3.,7.); c[:]=0
    if "heavy" in kind: n=np.round(10**r.uniform(4,7,N)).astype(int)
    rel=10.**r.integers(2,9); lim=rel*size*.5; phi=cubic if kind=="two peaks" else (LogLinearPhi.phi if r.random()<.5 else ratio)
    if kind=="two peaks": size=1.; lim=rel*1.
    a=fit(getattr(sp,D),phi,lim,x,z/size,c,n)
    free=None
    if kind!="two peaks":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: m=sp.PH(getattr(sp,D)).fit(x,Z=z,c=c,n=n); free=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
            except Exception as e: free=[type(e).__name__,None,[str(e)[:80]]]
    out.write(json.dumps([seed,kind,D,phi is LogLinearPhi.phi,rel,size,a,free])+"\n"); out.flush()
