import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
exec(open("t5.py").read().split("for alg in")[0].split("# (c)")[0]); inf=np.inf
X=[[3.,3],[5,5],[8,8],[9,9],[4,7]]; c=[0,0,0,0,2]
for e in("Kaplan-Meier","Nelson-Aalen"):
  for k in(0,1,4,40,300,3000):
    m=sp.Turnbull.fit(x=X+([[0.,0.]] if k else []),c=c+([1] if k else []),n=[1]*5+([k] if k else []),turnbull_estimator=e); print(e,"silent",k,"sf(5.5)",m.sf([5.5]).round(4),"cb",m.cb([5.5]).round(4).tolist(),"r",np.round(m.r,2)[:4],"d",np.round(m.d,2)[:4])
# exact and running only, same thing by Kaplan-Meier
for k in(0,300): m=sp.KaplanMeier.fit([3.,5,8,9]+[0.]*(k>0),c=[0]*4+[1]*(k>0),n=[1]*4+[k]*(k>0)); print("KM",k,m.cb([5.5]).round(4).tolist())
for k in(0,300): m=sp.Turnbull.fit([3.,5,8,9]+[0.]*(k>0),c=[0]*4+[1]*(k>0),n=[1]*4+[k]*(k>0),turnbull_estimator="Kaplan-Meier"); print("Turnbull of exact rows",k,m.cb([5.5]).round(4).tolist())
# running late, at an age that is not 0: does it tighten too?
