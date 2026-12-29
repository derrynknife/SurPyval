import warnings, copy, sys, traceback; import numpy as np, surpyval as sp
warnings.simplefilter("ignore"); sys.setrecursionlimit(400)
P = dict(Weibull=(10.,2.), Exponential=(.1,), Gamma=(2.,.2), LogNormal=(2.,.5), LogLogistic=(10.,3.), ExpoWeibull=(10.,2.,1.3),
 Normal=(10.,2.), Gumbel=(10.,2.), GumbelLEV=(10.,2.), Logistic=(10.,2.), Rayleigh=(8.,), Gompertz=(.1,.05), BirnbaumSaunders=(.6,10.),
 InverseGaussian=(10.,30.), GeneralizedGamma=(2.,.5,.7), GeneralizedF=(2.,.5,.4,.6), Beta=(2.,3.), Uniform=(2.,20.),Beta4=(2.,3.,0.,5.),
 Poisson=(4.,),Geometric=(.2,),Binomial=(9.,.3),NegativeBinomial=(3.,.4),DiscreteWeibull=(.8,1.2),BetaGeometric=(3.,2.))
u=np.array([.05,.3,.6,.9])
print("the family's own answers asked for by super() in a law whose Hf is halved, against the family's:")
for n,p in P.items():
    if not hasattr(sp,n): print("no",n); continue
    B=getattr(sp,n); T=type(B); got=[]
    class H(T):
        def Hf(self,x,*q): return super().Hf(x,*q)/2
        def fam(self,name,*a): return getattr(super(),name)(*a)
    h=H("Mine")
    for f,a in (("qf",(u,)),("mean",()),("moment",(2,)),("entropy",()),("isf",(u,)),("cs",(np.array([.2]),np.array([.1]))),("var",()),("mode",()),("sf",(np.array([.3,4.]),)),("log_df",(np.array([.3,4.]),))):
        if not hasattr(T,f): continue
        try: w=getattr(B,f)(*a,*p)
        except Exception: continue
        try:
            g=h.fam(f,*a,*p); ok=np.allclose(g,w,rtol=1e-6,equal_nan=True)
            if not ok: got.append(f"{f}: {np.ravel(g)[:2]} for {np.ravel(w)[:2]}")
        except RecursionError: got.append(f+": RECURSION")
        except Exception as e: got.append(f"{f}: {type(e).__name__} {str(e)[:80]}")
    print(f"  {n}:", "; ".join(got) or "right")
C=sp.CrowAMSAA; o=copy.copy(C); print("a copy is another object:",o is not C)
o.cif=lambda x,*p: C.cif(x,*p)/2
t=np.array([2.,9,15,22,31,34,40,47,49,55.])
for f in (lambda:o.cif(5.,7.,1.1),lambda:C.cif(5.,7.,1.1),lambda:o.iif(5.,7.,1.1),lambda:C.iif(5.,7.,1.1),lambda:o.fit(t).params):
    try: print(f())
    except RecursionError:
        s=traceback.format_exc().splitlines(); print("RECURSION"); print("\n".join(s[1:3]+s[-14:]))
