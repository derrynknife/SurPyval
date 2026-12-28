import sys
import numpy as np, time, warnings
from sets import sample,M
warnings.simplefilter("ignore")
for k in("PO","AFT","LPO"):
  for n in(200,20000):
    a=[sample(s,"run",n,2,k!="LPO") for s in range(5)]; T=[]
    M[k].fit(a[0][0],a[0][1],c=a[0][2],n=a[0][3])
    for r in range(3):
      for x,Z,c,m in a:
        t=time.perf_counter(); M[k].fit(x,Z,c=c); T.append(time.perf_counter()-t)
    print(sys.argv[1],k,n,"median ms %.1f"%(1e3*np.median(T)))
