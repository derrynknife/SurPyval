"""Processes of a user's own, and models built on a user's law, written with super()."""
import warnings, copy, sys, numpy as np, surpyval as sp
sys.setrecursionlimit(500)
def show(tag,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except RecursionError: r="RECURSION"
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:260]}"
    print(f"- {tag}: {r}"); [print("     warn:",str(v.message)[:260]) for v in w[:2]]
t=np.array([2.,9,15,22,31,34,40,47,49,35.]); C=sp.CrowAMSAA
names=[n for n in ("CrowAMSAA","Duane","CoxLewis","GoelOkumoto","MusaOkumoto","HPP") if hasattr(sp,n)]
for n in names:
    B=getattr(sp,n); T=type(B)
    class Half(T):
        def cif(self,x,*p): return super().cif(x,*p)/2
    class Quarter(Half):
        def iif(self,x,*p): return super().iif(x,*p)/2
        def cif(self,x,*p): return super().cif(x,*p)/2
    class Rate(T):
        def iif(self,x,*p): return super().iif(x,*p)/2
    t=np.array([1.,2,3,5,7,10,14,19,26,35.]); m=B.fit(t); show(n,lambda:(np.round(m.params,5),round(float(m.cif(35.)),4)))
    show(n+" half",lambda:(lambda q:(np.round(q.params,5),round(float(q.cif(35.)),4)))(Half().fit(t)))
    show(n+" quarter",lambda:(lambda q:(np.round(q.params,5),round(float(q.cif(35.)),4)))(Quarter().fit(t)))
    show(n+" rate only",lambda:Rate().fit(t).params)

x=np.array([3.,5,7,8,9,12,15,18.,4,6]); Z=np.array([0,1,0,1,0,1,1,0,0,1.])[:,None]
class H(type(sp.Weibull)):
    def Hf(self,x,*p): return super().Hf(x,*p)/2
h=H("Mine"); k=2**.5
for nm,mk in dict(PH="PH",AFT="AFT",PO="PO",AH="AH",AL="AL").items():
    if not hasattr(sp,mk): continue
    F=getattr(sp,mk)
    show(nm,lambda:(np.round(F(sp.Weibull).fit(x,Z=Z).neg_ll(),6),np.round(F(h).fit(x,Z=Z).neg_ll(),6)))
