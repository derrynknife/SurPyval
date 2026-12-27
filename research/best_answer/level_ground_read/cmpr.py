import pickle,numpy as np,sys
a,b=[{r[0]:r for r in pickle.load(open(f,"rb"))} for f in(sys.argv[1],sys.argv[2])]
P=("verified","proven","not proven")
from collections import Counter
tr=Counter(); n=0
for s in sorted(set(a)&set(b)):
    p,q=a[s],b[s]; n+=1
    if (p[3] is None)!=(q[3] is None): print("CHANGED refusal",p[:6],q[:6]); continue
    if p[3] is None: tr["both refuse"]+=1; continue
    d=q[3]-p[3]; tr[(p[5],q[5],"up" if d>1e-6 else "down" if d<-1e-6 else "same")]+=1
    if abs(d)>1e-6 or p[5]!=q[5]: print(s,p[1],p[2],f"{p[3]:.7f} -> {q[3]:.7f} (by hand {p[4]} -> {q[4]})",p[5],"->",q[5],np.round(q[6],4))
    if q[4] is not None and abs(q[4]-q[3])>1e-5*max(1,abs(q[3])): print("   HAND differs",s,q[1:6],"old:",p[3:6])
print(n); [print(k,v) for k,v in tr.items()]
print("seconds",sum(a[s][7] for s in set(a)&set(b)),sum(b[s][7] for s in set(a)&set(b)))
