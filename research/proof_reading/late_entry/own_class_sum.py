import json,collections
import glob
N=sum((json.load(open(f)) for f in sorted(glob.glob("new_*.json"))),[])
for t in("dev","before"):
    O={tuple(r[:4]):r for r in json.load(open(t+".json"))}; C=collections.Counter()
    for q in N:
        p=O.get(tuple(q[:4]))
        if q[0]!="ours" or p is None: continue
        same=p[4:8]==q[4:8] or (p[5] is not None and q[5] is not None and p[4]==q[4] and abs(p[5]-q[5])<1e-7 and p[7]==q[7]); C["same" if same else "differs"]+=1
        if not same: print(t,q[:4],p[4:6],q[4:6],"words" if p[4]==q[4] else "",(str(p[6])[:130],str(q[6])[:130]) if p[6]!=q[6] and q[5] is None else [w[:80] for w in set(p[7])^set(q[7])])
    print(t,C)
G=collections.Counter()
for q in N:
    if q[0]=="ours": continue
    o=next(r for r in N if r[0]=="ours" and r[1:3]==q[1:3]); told=any("a model of your own" in w for w in q[7]); G[q[2],q[3],"ours:"+o[4],"user's:"+q[4],"told" if told else "","warned" if q[7] else "",str(q[8])]+=1
    if q[9]>10: print("slow",q[:5],q[9])
[print(v,k) for k,v in sorted(G.items(),key=str)]
