import json,sys; from collections import Counter
R=lambda d:{json.loads(l)[0]:json.loads(l) for i in (0,1) for l in open(f"{d}_{i}") if l.endswith("\n")}
a,b=R(sys.argv[1]),R(sys.argv[2]); C=Counter(); k=[s for s in a if s in b]
for s in k:
    x,y=a[s],b[s]; C[(x[1],y[6],"warned" if y[9] else "SILENT","->",x[6],"warned" if x[9] else "SILENT")]+=1
for q,v in sorted(C.items()): print(v,*q)
for s in k:
    if a[s][1]!="one failure" and not a[s][9]: print("still silent",a[s])
    if a[s][1]=="one failure" and (a[s][6],b[s][6])!=(b[s][6],a[s][6]): print("one failure changed",a[s],b[s][6:9])
print("time",sum(a[s][10] for s in k),sum(b[s][10] for s in k))
