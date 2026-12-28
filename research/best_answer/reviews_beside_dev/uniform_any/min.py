import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); inf=np.inf; U=sp.Uniform
def go(_t,**k):
    try: M=U.fit(**k); print(_t,M.params,M.maximum)
    except Exception as e: print(_t,type(e).__name__,str(e)[:230])
go("rounded failures and ranges",xl=[4,2,1,9,9,8,2,0,4],xr=[4,3,2,9,9,10,5,0,4])
for u in (1,1e6,1e-6): go("same x %g"%u,xl=np.array([4,2,1,9,9,8,2,0,4])*u,xr=np.array([4,3,2,9,9,10,5,0,4])*u)
for u in (1,1e6): go("about 0, x %g"%u,xl=np.array([-inf,0,-inf])*u,xr=np.array([0,3,0])*u,tr=np.array([2,4,4])*u)
for d in (0,1,5): go("about %d"%d,xl=np.array([-inf,0,-inf])+d,xr=np.array([0,3,0])+d,tr=np.array([2,4,4])+d)
for u in (1,1e-6): go("singular x %g"%u,xl=np.array([1.,1,5,1,1,5])*u,xr=np.array([5.,5,8,5,5,8])*u,n=[6,1,5,3,3,3])
import datetime; t0=1.7e18; go("ns since 1970, ms apart",x=t0+np.array([3e6,5e6,9e6,12e6,7e6]),c=[0,0,0,1,-1]); go("s apart",x=t0+np.array([3e9,5e9,9e9,12e9,7e9]),c=[0,0,0,1,-1])
from surpyval.univariate.parametric.fitters import uniform_search as S
o=S._place
def p(data,a,b,high,climbs=False):
    r=o(data,a,b,high,climbs); print("   place",repr(a),repr(b),high,"alpha",data.alpha,"beta",data.beta,"flat",r and r.flat); return r
S._place=p; go("why",xl=[4,2,1,9,9,8,2,0,4],xr=[4,3,2,9,9,10,5,0,4])
