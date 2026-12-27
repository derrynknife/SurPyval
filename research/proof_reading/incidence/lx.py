import sys; sys.path.append(sys.argv[1])
import numpy as np,surpyval as sp,mpmath as mp; mp.mp.dps=40; from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR
a,b,mu=[.4631677966526257,.03571176604134612,.4178066490481388]; X=sp.ExpoWeibull.from_params([a,b,mu]); la,lb=1.3755219809784147,.0030690324905350004; L=sp.LogLogistic.from_params([la,lb])
p=np.array([1e-6,1e-4,1e-2,.1,.5]); print("ff(qf(p))/p-1",X.ff(X.qf(p))/p-1); F=lambda y:(1-mp.exp(-mp.exp(b*(y-mp.log(a)))))**mp.mpf(mu); S=lambda y:1/(1+mp.exp(lb*(y-mp.log(la)))); G=lambda y:1-S(y)
x=np.array([1e-300,1e-250,1e-100,1e-9,3.]); print("ff against mine",[float(X.ff(v)/F(mp.log(mp.mpf(float(v))))-1) for v in x])
top=mp.log(3); g=lambda y:mp.diff(F,y)*S(y); h=lambda y:mp.diff(G,y)*(1-F(y)); pts=[-mp.mpf(k) for k in (30000,20000,12000,8000,5000,3000,2000,1200,800,500,300,200,100,50,20,10)]+[mp.mpf(0),top]
P=PCR.from_fitted({"L":L,"X":X}); cx=mp.quad(g,pts); cl=mp.quad(h,pts); print("X",P.cif(3.,"X"),float(cx),"rel %.1e"%(P.cif(3.,"X")/float(cx)-1),"L",P.cif(3.,"L"),float(cl),"rel %.1e"%(P.cif(3.,"L")/float(cl)-1),"sum",float(cx+cl),P.ff(3.))
from surpyval.univariate.competing_risks import _early_ages as A; from surpyval.univariate.competing_risks.parametric.parametric_competing_risks import _from_start as f
print("lines",[A._line(f(m)) is not None for m in (L,X)], A.EarlyAges.of(f(X),lambda:[f(L)],np.array([X.ff(3.)])),A.EarlyAges.of(f(L),lambda:[f(X)],np.array([L.ff(3.)])))
