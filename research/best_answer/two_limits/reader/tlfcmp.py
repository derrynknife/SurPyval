import json,sys,collections
S=sys.argv[1]; L=lambda w:[json.loads(l) for i in(0,1) for l in open(f"{S}/tlf_{w}_{i}.txt") if l[0]=="["]
a={x[0]:x for x in L("sw2")}; b={x[0]:x for x in L("sw")}; print(len(a),len(b)); C=collections.Counter()
for s in sorted(a.keys()&b.keys()):
    p,q=a[s],b[s]; C[(p[4][:40],q[4][:40])]+=1
    if p!=q: print(s,p[1:4],"\n  dev",p[4:],"\n  new",q[4:],"\n  dLL",q[5]-p[5] if len(p)>5<len(q) else None)
print(*C.items(),sep="\n")
