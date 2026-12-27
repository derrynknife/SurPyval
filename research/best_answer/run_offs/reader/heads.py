import json
def L(d):
    o={}
    for i in "01":
        for l in open(f"../wt/{d}bk_sw_{i}"): x=json.loads(l); o[x[0],x[1]]=x
    return o
a,b=L("old2/"),L(""); 
for k in sorted(a.keys()&b.keys()):
    p,q=a[k],b[k]
    if p[2:4]!=q[2:4] and (len(p)!=8 or p[2]!=q[2] or abs(p[3]-q[3])>1e-9): print(k,p[2:4],q[2:4])
print(len(a.keys()&b.keys()))
