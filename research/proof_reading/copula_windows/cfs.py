import json,collections
a,b=({r[0]:r for k in (0,1) for r in json.load(open(f"g_{t}_{k}.json"))} for t in ("dv","cw")); I=sorted(set(a)&set(b))
for l in (0,1):
    J=[i for i in I if i%2==l]; print("LATE" if l else "ORDINARY",len(J),"to the bit",sum(a[i][2:5]==b[i][2:5] for i in J),"s dev",round(sum(a[i][6] for i in J)),"now",round(sum(b[i][6] for i in J)),"slowest",max((round(b[i][6],1),round(a[i][6],1),i) for i in J),collections.Counter((a[i][2],b[i][2]) for i in J))
    for i in J:
        x,y=a[i],b[i]
        if x[2:5]!=y[2:5]: print("  ",i,x[1],x[2],x[3],"warned" if x[5] else "silent","->",y[2],y[3] if y[3] is not None else y[4],"warned" if y[5] else "silent",[["%.3g"%v for v in q] for q in y[4]] if l and y[3] is not None else "")
