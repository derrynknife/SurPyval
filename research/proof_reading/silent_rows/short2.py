"""LogNormal additive hazards with a unit running at 0 that holds the fit: where does the search stop?"""
import sys,json,warnings,numpy as np,surpyval as sp
out=[]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([2346,7] if i<0 else [20461226,56,i]); Z=r.normal(size=(60,2)); x=5*np.exp(.4*Z[:,0])*r.weibull(.7,60)+1e-3; c=(x>8).astype(int); x=np.minimum(x,8.); z=np.array([1.,-1.])
    if i>=0:
        b=sp.LogNormalAH
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); b=sp.LogNormalAH.fit(x,Z=Z,c=c).params[2:]
        z=np.where(b>0,-1.,1.)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=sp.LogNormalAH.fit(np.r_[x,0],Z=np.r_[Z,[z]],c=np.r_[c,1])
    out.append((i,m.maximum,float(m.neg_ll()),m.held_at if hasattr(m,"held_at") else "-",len(w)))
json.dump(out,open(sys.argv[1],"w"))
