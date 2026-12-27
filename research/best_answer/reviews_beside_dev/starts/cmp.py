import json,sys,collections
L=lambda f:{json.dumps(r[0]):r[1:] for l in open(f) for r in [json.loads(l)]}
A,B=L(sys.argv[1]),L(sys.argv[2]); K=[k for k in A if k in B]; h=lambda v:float.fromhex(v) if v!="ERR" else None
C=collections.Counter(); D=[]
for k in K:
    a,b=A[k],B[k]; ka=json.loads(k)[-1]
    if a==b: C["same"]+=1; continue
    w=("ERROR/"if "ERR" in(a[0][0],b[0][0]) else "")+("label " if a[0][1]!=b[0][1] else "")+("warnings " if a[1]!=b[1] else "")or "digits"
    C[(w,ka)]+=1; D.append((w,k,a[0][1],b[0][1],h(a[0][0]),h(b[0][0]),[q[:60] for q in a[1]],[q[:60] for q in b[1]]))
print(len(K),C); [print(d) for d in D if d[0]!="digits"][:0]
for d in [d for d in D if d[0]!="digits"][:12]: print(d)
for d in [d for d in D if d[0]=="digits" and abs(d[4]-d[5])>1e-6][:8]: print("ll",d[:6])
