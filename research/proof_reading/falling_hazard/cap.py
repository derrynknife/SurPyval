"""Steep hazards in very wide windows, holding next to nothing: does the limit on pieces cost a right answer? (Gompertz PH and AH, 400 digits)"""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,surpyval as sp; mp.mp.dps=400
from surpyval.univariate.regression import _likelihood as L; from surpyval.univariate.parametric import _rate_across as R
old=R._pieces; N=[0]
def w(*a): o=old(*a); N[0]=len(o[0][0]); return o
R._pieces=w; r=np.random.default_rng(204619); worst=[0,None]; most=0; bad=0; capped=0; n=0
while n<1500:
    a=-10**r.uniform(-1,2); b=10**r.uniform(-12,1); lo=10**r.uniform(-1,2.5); hi=lo*10**(r.uniform(0,300) if n%2 else r.uniform(0,4)); g=[0.,10**r.uniform(-14,-6)][n%3==0]; F=sp.AH(sp.Gompertz) if g else sp.PH(sp.Gompertz)
    if a*lo<-600 or (g and g*hi>1e3): continue
    H=lambda x:mp.mpf(b)/mp.mpf(a)*mp.expm1(mp.mpf(a)*x)+mp.mpf(g)*x; h=H(mp.mpf(lo)); e=-h+mp.log(-mp.expm1(h-H(mp.mpf(hi))))
    if not e>-650: continue
    N[0]=0; got=L.model_log_window(F,np.array([lo]),np.array([hi]),np.ones((1,1)),a,b,g)[0]; d=abs(got-float(e)); n+=1; most=max(most,N[0]); capped+=N[0]>=200; bad+=not d<1e-6; (not d<1e-6) and print("  start",round(lo,3),"end over start %.1e"%(hi/lo),"shape times start",round(a*lo,1),"got",got,"exact",round(float(e),3),"added" if g else "")
    if not d<=worst[0]: worst=[d,(a,b,g,lo,hi,got,float(e),N[0])]
print("1500 windows, worst",worst,"over 1e-6:",bad,"most pieces",most,"at the limit",capped)
