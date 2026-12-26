# Two states left for each other, equal gaps: the shares seen to move add to exactly 1 (no best answer), or to a hair less
import numpy as np, warnings
from math import gcd
warnings.simplefilter("ignore")
bad=[(k,m) for m in range(2,400) for k in range(1,m) if k/m+(m-k)/m<1]
high=[(k,m,j,n) for m in range(2,60) for k in range(1,m) for n in range(2,60) for j in range(1,n) if k*n+j*m<m*n and k/m+j/n>=1]
bad2=[(k,m,j,n) for m in range(2,60) for k in range(1,m) for n in range(2,60) for j in range(1,n) if k*n+j*m==m*n and k/m+j/n<1]
print("exact sum 1, doubles below 1:",len(bad),bad[:3],len(bad2),bad2[:3]," below 1 exactly, doubles 1 or more:",len(high))
from surpyval.multistate import PanelMultiState
import inspect
print(inspect.signature(PanelMultiState.fit))
def data(k,m,j,n):
    s,t,i=[],[],[]; u=0
    for a,moves,tot in ((0,k,m),(1,j,n)):
        for r in range(tot):
            s+=[a,1-a if r<moves else a]; t+=[0.,1.]; i+=[u,u]; u+=1
    return i,t,s
for q in ([bad2[0]] if bad2 else [])+[(1,2,1,2),(1,3,1,2)]:
    i,t,s=data(*q)
    try:
        m=PanelMultiState.fit(i=i,x=t,s=s,transitions=[(0,1),(1,0)]) if 's' in inspect.signature(PanelMultiState.fit).parameters else PanelMultiState.fit(i,t,s,transitions=[(0,1),(1,0)])
        print(q,m.maximum,getattr(m,"maximum_exists",None),m.params, m.maximum_gap)
    except Exception as e: print(q,type(e).__name__,str(e)[:160])
