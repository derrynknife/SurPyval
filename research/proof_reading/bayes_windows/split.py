import json,numpy as np
a,b=(sum((json.load(open(f"w_{t}_{k}.json")) for k in (1,2)),[]) for t in ("bl","dv")); g=lambda R:np.array([r[5] for r in R]); T=np.array([r[4] for r in a]); d,o=np.abs(g(a)-T),np.abs(g(b)-T); real=lambda k:k in("Normal","Gumbel")
mix=np.array([real(r[0][0]) and any(not real(k) for k in r[0][1:]) for r in a]); steep=np.array([m and any((not real(k)) and (k=="LogNormal" and p[1]>1 or k!="LogNormal" and p[1]<1.5) for k,p in zip(r[0][1:],r[1][1:])) for m,r in zip(mix,a)])
for n,s in (("whole-line cause beside a steep start",steep),("whole-line beside another half-line",mix&~steep),("all others",~mix)): print(n,s.sum(),"over 1e-3",np.sum(d[s]>1e-3),"over 1e-4",np.sum(d[s]>1e-4),"over 1e-5",np.sum(d[s]>1e-5),"| dev",np.sum(~(o[s]<=1e-3)),np.sum(~(o[s]<=1e-4)),np.sum(~(o[s]<=1e-5)),"worst now",np.sort(d[s])[-3:])
w=d>o+1e-6; print("worse than dev:",w.sum(),"largest",[(float("%.1e"%d[i]),float("%.1e"%o[i]),a[i][0]) for i in np.argsort(-(d-o))[:5]])
from win import Law,truth
import mpmath as mp
