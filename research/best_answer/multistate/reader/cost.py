"""Plain fits, timed: the least of a few runs each."""
import time,warnings,tracemalloc
import numpy as np, surpyval as sp
from bat import visits,T,crisks
warnings.simplefilter("ignore")
def go(name,f,n=5):
    f(); b=[]
    for _ in range(n): t=time.perf_counter(); f(); b.append(time.perf_counter()-t)
    print(f"{name:42s}{min(b)*1e3:10.1f} ms",flush=True)
k,r,X,e,c=crisks(0)
for d in (sp.Weibull,sp.Exponential,sp.LogNormal): go("ParametricCompetingRisks windows "+d.name,lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,dist=d))
go("ParametricCompetingRisks exact",lambda:sp.ParametricCompetingRisks.fit(X[:,0]+1,e,c=np.where(c==1,1,0)))
rng=np.random.default_rng(5)
for m in (60,2000):
  for nm in ("two way","illness","recovery"):
    K,tr=T[nm]; x=np.tile(np.arange(5.),m)+0.; i=np.repeat(np.arange(m),5); P=np.array({"two way":[[.8,.2],[.4,.6]]}.get(nm,[[.7,.2,.1],[.3 if nm=="recovery" else 0,.5 if nm=="recovery" else .8,.2],[0,0,1.]])); s=np.zeros(m*5,int)
    for j in range(m*5):
        if j%5: s[j]=rng.choice(K,p=P[s[j-1]])
    go(f"PanelMultiState {nm} {m} units",lambda:sp.PanelMultiState.fit(x,s,i=i,transitions=tr),3)
    if m==60 and nm!="recovery": go(f"ParametricPanel Weibull {nm} {m}",lambda:sp.ParametricPanelMultiState.fit(x,s,i=i,transitions=tr,dist=sp.Weibull),1)
m=10000; x=np.sort(rng.random((m,6))*10,axis=1).ravel(); i=np.repeat(np.arange(m),6); s=np.zeros(m*6,int)
for j in range(m*6):
    if j%6: s[j]=rng.choice(2,p=[[.8,.2],[.4,.6]][s[j-1]])
tracemalloc.start(); t=time.perf_counter(); q=sp.PanelMultiState.fit(x,s,i=i,transitions=[(0,1),(1,0)]); print("50,000 gaps, all unequal:",round(time.perf_counter()-t,1),"s, peak",round(tracemalloc.get_traced_memory()[1]/1e6),"MB",q.maximum)
