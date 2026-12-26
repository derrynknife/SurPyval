# several causes and one, on the package's own atoms, by a likelihood and a search written here; unknown causes and right truncation too
import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from own import PH,exact; from gen import make
from surpyval.univariate.regression.proportional_hazards import _concave_baseline as B
warnings.simplefilter("ignore"); np.seterr(all="ignore"); real=B.shortfall; got={}
def spy(*a): got["a"]=(a[0] and a[0]._replace(cause=a[0].cause.copy()),*a[1:]); return real(*a)
B.shortfall=spy
class At(PH):
    def __init__(s,r,Z):
        K,m=r.allowed.shape; j=np.arange(m); s.K,s.M,s.n,s.Z=K,m,r.n,Z; s.run=r.cause==-1; s.e=np.where(r.cause==-2,-1,r.cause)
        s.risk=(j>=r.w[:,None])&(j<m); s.sup=(r.a[:,None]<=j)&(j<=r.b[:,None]); s.before=(r.w[:,None]<=j)&(j<r.a[:,None]); s.keep=np.ones(m,bool); s.off=np.where(r.allowed,0.,-200.).ravel()
    def ll(s,p):
        import autograd.numpy as anp
        q=s.K*s.Z.shape[1]; return PH.ll(s,anp.concatenate([p[:q],anp.where(s.off<0,-200.,p[q:])]))
rng=np.random.default_rng(int(sys.argv[1])); C=Counter(); bad=[]; t0=time.time()
while time.time()-t0<52:
    late=rng.random()<.4; K=2 if rng.random()<.85 else 3; q=int(rng.integers(1,3)); xl,xr,c,tl,Z,n,e=make(rng,late,K,q); E=np.where(e<0,None,np.array(["a","b","c"])[np.maximum(e,0)]).astype(object); kw={}
    if rng.random()<.25: E=np.where((c!=1)&(rng.random(len(c))<.25),None,E); kw["masked"]="include"
    if late: kw["tl"]=tl
    got.clear()
    try: m=sp.CoxPH.fit(np.column_stack([xl,xr]),Z,c=c,n=n,e=E,**kw)
    except Exception as ex: C["exc"]+=1; continue
    if not got: C["other route"]+=1; continue
    C[m.maximum]+=1
    if m.maximum!="verified": continue
    r,z,b,d=got["a"]; o=At(r,z); f=np.nan_to_num(np.ravel(b))
    full=np.zeros(r.allowed.shape); D=np.atleast_2d(d); full[:,:D.shape[1]]=D
    v,p=o.best(rng,4,f); gap=m.maximum_gap; dd=v-m.log_likelihood
    if dd>gap: 
        q0=K*z.shape[1]; pp=p.copy(); pp[q0:]=np.where(o.off<0,-200.,p[q0:]); dd=float(exact(o,pp))-m.log_likelihood; C["exact"]+=1
    C["equal"]+=abs(dd)<1e-5
    if dd>gap+1e-10*(1+abs(v)): bad.append((dd,gap,late,kw.get("masked"),xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),list(E),n.tolist(),Z.tolist()))
print(sys.argv[1],{str(k):int(v) for k,v in C.items()},"bad",len(bad)); [print(str(b)[:600]) for b in sorted(bad,key=lambda b:-b[0])[:3]]
