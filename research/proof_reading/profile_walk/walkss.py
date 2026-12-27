import json,collections,sys
a,b=({r[0]:r for k in range(int(sys.argv[1])) for r in json.load(open(f"q_{t}_{k}.json"))} for t in ("pw0","pw")); I=sorted(set(a)&set(b)); print(len(I),"fits, seconds",round(sum(a[i][6] for i in I)),round(sum(b[i][6] for i in I)),"walks",sum(len(a[i][7]) for i in I),sum(len(b[i][7]) for i in I),"points",sum(w[4] for i in I for w in a[i][7]),sum(w[4] for i in I for w in b[i][7]),"walk seconds",round(sum(w[5] for i in I for w in a[i][7])),round(sum(w[5] for i in I for w in b[i][7])),"answers",collections.Counter(w[1] for i in I for w in a[i][7]))
for i in I:
    if a[i][2:6]!=b[i][2:6]: print("FIT",i,a[i][1:4],"->",b[i][2:4],"warnings alike",a[i][5]==b[i][5],[ (x[:120],y[:120]) for x,y in zip(a[i][5],b[i][5]) if x!=y][:1])
    for u,v in zip(a[i][7],b[i][7]):
        if u[:3]!=v[:3]: print("WALK",i,a[i][1],u[:5],"->",v[:5])
print("slowest walks",sorted((round(w[5],1),round(v[5],1),i,a[i][1]) for i in I for w,v in zip(a[i][7],b[i][7]))[-5:])
