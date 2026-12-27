"""A profile whose maximum lies far out, and whose others' best value swings a little: the line along it leaves where the likelihood is a number, the last point does not."""
import numpy as onp,autograd.numpy as np; from surpyval.univariate.regression import _baseline_profile as B
for top in (-60.,-88.,-200.):
  for amp,fr in ((0.,1.),(.2,3.),(.3,5.),(.4,10.)):
    def fun(p):
        d=p[1]-amp*np.sin(fr*p[0]); return 1e-3*(p[0]-top)**2-np.log(1-d**2)
    n=[0]; pt=B.profile_point
    def cnt(*a): n[0]+=1; return pt(*a)
    B.profile_point=cnt; v=B.walk_profile(fun,onp.array([-15.,amp*onp.sin(-15*fr)]),0,one_sided=(0,)); B.profile_point=pt
    print("maximum at",top,"swing",amp,fr,"->",None if v is None else (v.kind,onp.round(v.res.x,3).tolist() if v.res is not None else v.running),n[0],"points")
