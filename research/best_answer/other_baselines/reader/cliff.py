"""A likelihood with a maximum just before a steep fall (finite all the way): the
walk of dev and that of the branch, from many starts.  f = -loglik in u."""
import sys,numpy as np,autograd.numpy as anp; from collections import Counter
sys.path.insert(0,"../wt"); import bp_old as O, surpyval.univariate.regression._baseline_profile as N
np.seterr(all="ignore")
class Many(Exception): pass
def walk(mod,f,x,cap=3000):
    c=[0]; p=mod.profile_point
    def pp(*a):
        c[0]+=1
        if c[0]>cap: raise Many
        return p(*a)
    mod.profile_point=pp
    try: r=mod.walk_profile(f,np.array(x),0,one_sided=(0,)); return ("none" if r is None else r.kind),c[0],None if r is None or r.res is None else round(float(r.res.x[0]),4)
    except Many: return "endless",c[0],None
    finally: mod.profile_point=p
for k in (3.,30.,300.,3e3,3e4,1e6):
    C=Counter(); ex=None; mo=mn=0
    for u0 in np.linspace(-30,-10,81):
        f=lambda p:0.1*p[0]+anp.exp(anp.minimum(-k*(p[0]+40.3),600.))+(p[1]-1.)**2
        o,n=walk(O,f,[u0,1.]),walk(N,f,[u0,1.]); C[(o[0],"->",n[0])]+=1; mo=max(mo,o[1]);mn=max(mn,n[1])
        if o[0]!=n[0] and ex is None: ex=(u0,o,n)
    print("steepness",k,"peak at",round(-40.3+np.log(10*k)/k,4),dict(C),"points at most",mo,mn,ex)
