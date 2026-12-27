"""What fits by the other measures say of there being a best answer must not hang on the unit."""
import surpyval as sp,numpy as np,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters.moments_proof import solution_exists
X={"plain":np.array([3.,5,8,13]),"skewed":np.array([3.,4,5,20]),"tight":np.array([3.,3.1,3.2,3.9]),"left":np.array([1.,8,9,9.5])}
U=(1e-300,1e-200,1e-170,1e-150,1e-100,1e-20,1,1e20,1e100,1e150,1e160,1e200,1e300)
for off in(False,True):
    for f in("Weibull","LogLogistic","LogNormal","Gamma","Normal","Gumbel","GumbelLEV","Logistic","InverseGaussian","BirnbaumSaunders","Uniform","Exponential","Rayleigh"):
        for k,x in X.items():
            def g(u):
                try: return solution_exists(getattr(sp,f),x*u,off)[0]
                except Exception as e: return type(e).__name__
            r=[g(u) for u in U]; one=g(1)
            wrong=[(u,v) for u,v in zip(U,r) if v is not None and v!=one]
            if wrong: print("MOM",f,"offset" if off else "",k,"at 1:",one,"but",wrong)
n=0
for f in("Weibull","LogLogistic","LogNormal","Gamma","Normal","Gumbel","GumbelLEV","Logistic","BirnbaumSaunders","Uniform","Exponential","Rayleigh","Gompertz"):
    for how in("MPS","MSE","MPP","MOM"):
        def g(u):
            try: m=getattr(sp,f).fit(X["plain"]*u,how=how); return m.maximum_exists,m.maximum_check().status
            except Exception as e: return (type(e).__name__,)
        one=g(1); w=[(u,g(u)) for u in(1e-200,1e-100,1e-20,1e20,1e100,1e200)]; w=[(u,v) for u,v in w if v[0] is not None and v!=one and not(v[0]==one[0] and v[1] in("exists",))]
        if w: print(how,f,"at 1:",one,"but",w)
