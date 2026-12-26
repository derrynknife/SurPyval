import copy,warnings,numpy as np,autograd.numpy as anp,surpyval as sp
from surpyval.univariate import regression as R
warnings.simplefilter("ignore")
src=open("ownreg.py").read().split("for i in range(6)")[0].split("print(")[0]; exec(src)
exec("def mult"+open("ownreg.py").read().split("def mult")[1].split("for i in range(6)")[0])
r=np.random.default_rng([20461226,99,0]); n=25; Z=r.normal(size=(n,1)); x=5*r.weibull(1.5,n)+.01; c=(r.random(n)<.2).astype(int)
m=f.fit(x,Z=Z,c=c); print("own class:",m.maximum,getattr(m,"maximum_exists",None))
try: k=m.maximum_check(); print("  check:",k)
except AttributeError as e: print("  ",e)
print("  kept:",{a:type(v).__name__ for a,v in m.__dict__.items() if hasattr(v,"__dict__")}, type(m.model).__module__)
try:
    from surpyval.utils.aliases import is_own; from surpyval.utils.maximum_check import options_of
    print("  is_own(fitter)",is_own(m.model),"options",options_of(m))
except Exception as e: print("  ",type(e).__name__,e)
def own_phi(Z,*params): return mult(Z,params)
g=R.ProportionalHazardsFitter("Mine",sp.Weibull,own_phi,"own",lambda Z:((None,None),),phi_param_map=lambda Z:{"b":0},phi_init=lambda Z:np.zeros(1))
m=g.fit(x,Z=Z,c=c); print("own multiplier, our class:",m.maximum,getattr(m,"maximum_exists",None),np.round(m.params,3))
for nm in ("WeibullPH","WeibullAFT","ExponentialPH","LogNormalAFT","WeibullPO","WeibullAH","WeibullDistributional"):
    b=getattr(sp,nm,None)
    if b is None: continue
    u=copy.copy(b); u.__class__=type("Mine",(type(b),),{"__module__":"mine"}); m=u.fit(x,Z=Z,c=c); o=b.fit(x,Z=Z,c=c); print(nm,"ours",o.maximum,"| user's class",m.maximum,getattr(m,"maximum_exists",None))
