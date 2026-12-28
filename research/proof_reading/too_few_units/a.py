"""Weighted fits whose robust covariance is now refused though the count is
enough: which, and what the sandwich was. PART SECONDS; seeds 20261228,2500."""
import sys,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.utils import weights as W
warnings.simplefilter("ignore"); part=int(sys.argv[1]); rng=np.random.default_rng([20261228,2500,part]); end=time.time()+float(sys.argv[2]); print(sp.__file__)
last=[]; keep=W.units_too_few
def spy(bread,s,n,w,rows):
    r=keep(bread,s,n,w,rows); free=np.any(bread!=0,axis=0)
    V=W.sandwich(bread,s,n,w)[np.ix_(free,free)]; e=W._in_standard_errors(np.asarray(bread,float),s,free); told=None
    if e is not None: told=np.linalg.svd(e*(np.sqrt(np.asarray(n,float))*w)[:,None],compute_uv=False)
    with np.errstate(all="ignore"): ratio=np.sqrt(np.diag(V)/np.diag(bread)[free])
    last[:]=[r,ratio,told,len(np.unique(rows,axis=0))]; return r
W.units_too_few=spy
import surpyval.univariate.parametric._weighted as U; U.units_too_few=spy
cnt=collections.Counter(); show=[]; near=[]
while time.time()<end:
    m=int(rng.choice([4,6,10,30,200])); law=str(rng.choice(["Weibull","Normal","LogNormal","Gumbel","Gamma","LogLogistic","Exponential","WeibullPH","WeibullAFT","LogNormalAFT","ExponentialPH","GompertzPH"]))
    x=rng.weibull(2,m)*10+.5; c=(rng.random(m)<rng.choice([0,.3,.7]))*1; c[:2]=0
    how=str(rng.choice(["even","uneven","very uneven","one tiny","one huge","few heavy"])); w=np.exp(rng.normal(0,{"even":.3,"uneven":2}.get(how,6 if how=="very uneven" else 0),m))
    if how=="one tiny": w[rng.integers(m)]=10.**rng.uniform(-12,-3)
    if how=="one huge": w[rng.integers(m)]=10.**rng.uniform(3,12)
    if how=="few heavy": w[:]=10.**rng.uniform(-8,-1); w[:3]=1
    kw={}; kind="none"
    if law[-2:] in("PH","FT"):
        kind=str(rng.choice(["one","dummy","singleton","levels","near alike"]))
        Z=rng.normal(size=(m,1))
        if kind=="dummy": Z=(rng.random((m,1))<.5)*1.; Z[0]=0;Z[1]=1
        if kind=="singleton": Z=np.zeros((m,2)); Z[0,0]=1; Z[:,1]=rng.normal(size=m)
        if kind=="levels": g=rng.integers(0,3,m); Z=np.eye(3)[g][:,1:]
        if kind=="near alike": Z=np.column_stack([Z[:,0],Z[:,0]+1e-3*rng.normal(size=m)])
        kw["Z"]=Z
    last.clear()
    try: M=getattr(sp,law).fit(x,c=c,w=w,**kw); C=M.covariance() if kw else None
    except Exception as e:
        if not last: cnt[(kind,how,type(e).__name__)]+=1; continue
    if not last: cnt["no look"]+=1; continue
    r,ratio,told,G=last; k=len(ratio); cnt[("dist" if not kw else kind,how,"kept" if r is None else ("count" if G<=k else "RANK"))]+=1
    if r is not None and G>k: show.append((law,kind,how,m,tuple(r),G,np.round(ratio,6).tolist(),None if told is None else ["%.1e"%t for t in told]))
    if r is None and told is not None: near.append((told[-1],law,kind,how,m))
for a,b in sorted(cnt.items(),key=str): print("  ",a,b)
print(len(show)); by=collections.defaultdict(list); [by[(s[1],s[2])].append(s) for s in show]
for v in by.values():
    for s in v[:3]: print(s)
print("least told of the kept",sorted(near)[:5])
