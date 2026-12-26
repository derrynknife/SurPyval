"""Two-stage fits of joint models: which data are refused, and by what. Seeds fixed."""
import sys, warnings, numpy as np
from surpyval import JointPH, Weibull, WeibullJointAFT, WeibullJointPH
from surpyval.degradation import LinearPath, QuadraticPath, LloydLipowPath, SplinePath
from surpyval.degradation import path_models as pm
warnings.simplefilter("ignore")
def items(n, seed):
    r=np.random.default_rng(seed); a=r.normal(1,.3,n).round(2); b=r.normal(.5,.1,n).round(2)
    x=(8*r.weibull(1.8,n)+.6).round(2); return a,b,np.minimum(x,6.),(x>6).astype(int),r
def read(x,f,sd=0,r=None):
    return [{float(t):round(float(f(i,t)),4)+(r.normal(0,sd) if sd else 0) for t in np.arange(.5,l,.5)} for i,l in enumerate(x)]
def go(tag,f):
    try:
        m=f(); print(tag,"|",m.maximum,"|",np.array2string(np.asarray(m.params),precision=5,max_line_width=250))
    except Exception as e: print(tag,"|",type(e).__name__,"|",str(e)[:150])
Mine=type("Mine",(type(LinearPath),),{})
PS={"lin":LinearPath,"quad":QuadraticPath,"ll":LloydLipowPath,"spl":SplinePath(knots=[2.,4.],boundary=(0.,6.)),"mine":Mine()}
for s in (1,2,3):
  a,b,x,c,r=items(25,s)
  F={"lin":lambda i,t:a[i]+b[i]*t,"quad":lambda i,t:a[i]+b[i]*t-.05*t*t,"ll":lambda i,t:a[i]+4-b[i]/t,"spl":lambda i,t:a[i]+b[i]*t,"mine":lambda i,t:a[i]+b[i]*t}
  for k,p in PS.items():
    for how in ("two-stage","MLE"):
      if how=="MLE" and s>1: continue
      go(f"noise-free {s} {k} {how}",lambda:JointPH(Weibull,path_model=p).fit(x=x,c=c,markers=read(x,F[k]),how=how))
  go(f"aft {s}",lambda:WeibullJointAFT.fit(x=x,c=c,markers=read(x,F["lin"]),how="two-stage"))
  mk=read(x,F["lin"],.1,r)
  z=(c==0).astype(float)
  for how in ("two-stage","MLE"):
    go(f"separated {s} {how}",lambda:WeibullJointPH.fit(x=x,c=c,Z=z,markers=mk,how=how))
    g=(np.arange(25)%2).astype(float); xx=np.where(g>0,5.,3.)
    go(f"exact ages {s} {how}",lambda:WeibullJointPH.fit(x=xx,Z=g,markers=read(xx,F["lin"],.1,r),how=how))
