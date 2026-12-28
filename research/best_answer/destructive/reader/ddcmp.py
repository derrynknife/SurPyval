import json,sys,numpy as np; from collections import Counter
sys.path.insert(0,"../wt"); D=sys.argv[1] if len(sys.argv)>1 else "dd1"
L=lambda f:{x[0]:x for k in (0,1) for x in map(json.loads,open(f"../wt/{D}/{f}_{k}"))}
a,b=L("old"),L("new"); C=Counter(); T=[0,0]; W=[]; below=[]; down=[]; settled=[]
for s in sorted(a.keys()&b.keys()):
    p,q=a[s],b[s]; o,n=p[5],q[5]; T[0]+=p[7]; T[1]+=q[7]; W.append((round(q[7]-p[7],2),s,q[1],p[7]))
    hp=o[1] if len(o)==5 else None; hq=n[1] if len(n)==5 else None; d=None if hp is None or hq is None or not np.isfinite(hp) else hq-hp
    par=o[:3]==n[:3]; C[q[1],o[0],n[0],"same" if par else "up" if d is not None and d>1e-6 else "DOWN" if d is not None and d<-1e-6 else "nan before" if d is None else "level"]+=1
    if not par and o[0] in("verified","not proven"): settled.append((s,q[1:5],o[:3],n[:3],None if d is None else round(d,8)))
    if d is not None and d<-1e-6: down.append((s,q[1:5],o[:3],n[:3],d))
    if q[8] and q[8][0] is not None and hq is not None and q[8][0]>hq+1e-5: below.append((s,q[1:5],n[0],hq,n[2],"mine +%.3g"%(q[8][0]-hq),[round(v,1) for v in q[8][1]],[w[:70] for w in q[6]]))
print(len(a.keys()&b.keys()),T,sorted(W,reverse=True)[:6]); [print(*x) for x in sorted(C.items())]
for nm,l in(("PASSED IN DEV AND CHANGED",settled),("DOWN",down),("BELOW MINE",below)): print("##",nm,len(l)); [print("  ",*x) for x in l[:45]]
