"""The curve that _at_its_limit reads beside a fit with that coefficient held
far out: random lives with one stress, of every kind. Seeds 0..399 fixed."""
import warnings,collections,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.degradation._bounds import _at_its_limit
from surpyval.utils.no_maximum import fit_anyway
F=[sp.AFT(sp.Weibull),sp.AFT(sp.LogNormal),sp.PH(sp.Weibull),sp.PO(sp.LogLogistic),sp.AFT(sp.Exponential),sp.PH(sp.Exponential),sp.PH(sp.Gamma),sp.AFT(sp.LogLogistic)]
n=collections.Counter(); worst=0
for s in range(400):
    r=np.random.default_rng([3131,s]); m=int(r.integers(5,16)); z=r.choice([[0.,1.],[0.,-2.],[0.,.5,1.5],[0.,1.,-1.],[1.,2.]][s%5],m); x=5*r.weibull(2,m)+1; c=np.where(z==0,r.choice([0,0,1],m),1); kw={}
    if s%4==1: c=np.where(z!=0,r.choice([1,-1],m),c)
    if s%4==2: c=np.where(z!=0,-1,c)
    if s%6==5: kw["tl"]=np.where(c==-1,0,x*.5)
    Z=z[:,None]
    if s%3==0: Z=np.column_stack([z,r.normal(size=m)])
    if s%3==1: Z=np.column_stack([z,np.where(z==0,0.,r.choice([0.,1.,2.],m))])
    f=F[s%8]
    try:
        with fit_anyway(): life=f.fit(x,Z=Z,c=c,**kw)
    except Exception as e: n["no fit "+type(e).__name__]+=1; continue
    q=np.array([[0.],[1.],[-1.],[.2]]); q=np.hstack([q,np.full((4,Z.shape[1]-1),.3)]); at=np.full(4,5.)
    rows=_at_its_limit(life,q)
    if rows is None: n["none, "+str(life.maximum)+(" one ran off" if len(getattr(life,"_runaway",None) or {})==1 else "")]+=1; continue
    j=list(life._runaway)[0]-life.k_dist; q=np.full((4,Z.shape[1]),.3); q[:,j]=[0,1,-1,.2]; rows=_at_its_limit(life,q)
    z=Z[:,j]; Z=np.column_stack([z,np.delete(Z,j,1)]); q1=np.column_stack([q[:,j],np.delete(q,j,1)])
    got=life.sf(at,rows); was=life.sf(at,q); o=z==0; k2={k:v[o] for k,v in kw.items()}
    try:
        with fit_anyway(): lim=(f.fit(x[o],Z=Z[o][:,1:],c=c[o],**k2) if Z.shape[1]>1 else f.dist.fit(x[o],c=c[o],**k2))
    except Exception as e: n["at 0 alone: "+type(e).__name__]+=1; continue
    base=lim.sf(at[:1],q1[:1,1:]) if Z.shape[1]>1 else lim.sf(at[:1])
    # beyond 0 each side outlives everything (1) or nothing (0), as its own units say
    up={v:{1.} if (c[z==v]==1).any() else set() for v in set(z) if v}; ok=True
    for v in set(z)-{0.}:
        k=1 if v>0 else 2; seen=c[z==v]; 
        if (seen==1).any() and got[k]!=1: ok=False
        if (seen==-1).any() and got[k]>1e-200: ok=False
    e=abs(float(np.ravel(base)[0])-got[0]); worst=max(worst,e); n["read at its limit"]+=1
    if (seen==1).any() and (c[z!=0]==-1).any(): n["with both kinds"]+=1
    if len({got[1],got[2]})!=2 or got[1]!=got[3] or not ok or e>1e-3: n["off"]+=1; print("off",s,f._repr_name(),lim.maximum,"got",got,"at 0 alone",base,"before",was,"LL",life.neg_ll(),lim.neg_ll(),dict(zip(z,c)))
print(dict(n),"worst",worst)
