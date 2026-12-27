import json,sys,glob,collections as co
def L(t):
    d={}
    for f in sorted(glob.glob(f"{t}_[0-9]*.jsonl")):
        for l in open(f):
            r=json.loads(l)
            if r!=["done"]: d[tuple(r[0])]=r[1:]
    return d
A,B=L(sys.argv[1]),L(sys.argv[2]); C=co.Counter(); S=co.defaultdict(list); K=A.keys()&B.keys()
def lab(v): return v[1]
for k in K:
    a,b=A[k],B[k]
    if a[1]=="LATE" or b[1]=="LATE": w="too long: dev %s, now %s"%(a[1]=="LATE",b[1]=="LATE")
    elif a[0] is None and b[0] is None: w="refused by both" if a[1]==b[1] else "refused by both, another error"
    elif b[0] is None: w="NOW REFUSED BY A PROOF" if "NoFiniteMax" in b[1] else "NOW AN ERROR"
    elif a[0] is None: w="now fitted"
    else:
        d=b[0]-a[0]; t=1e-5*(1+abs(a[0])*.01); mps="MPS " if k[5]=="MPS" else ""
        if a[0]!=a[0] or b[0]!=b[0]: w="nan"
        elif d<-t: w=mps+"LOWER"
        elif d>t: w=mps+"higher"
        else: w="same" if a[:4]==b[:4] and a[4]==b[4] else "level, label %s -> %s"%(a[1],b[1]) if a[1]!=b[1] else "level"
        if a[4] and not b[4]: S["warning gone ("+w.split(",")[0]+")"].append(k); C["(warning gone)"]+=1
    C[w]+=1; S[w].append(k)
print("compared",len(K),"of",len(A),len(B)); [print("  ",n,w) for w,n in C.most_common()]
print("time",round(sum(A[k][5] for k in K)),round(sum(B[k][5] for k in K)))
m=int(sys.argv[3]) if len(sys.argv)>3 else 4
for w in sorted(S):
    if w in("same","level","refused by both","now fitted","higher","MPS higher"): continue
    print("--",w,len(S[w]),co.Counter((k[0],k[5]) for k in S[w]).most_common(6))
    for k in sorted(S[w],key=str)[:m]: print("    ",k,"| dev",A[k][0],A[k][1],A[k][2][:110],A[k][4][:1],"| now",B[k][0],B[k][1],B[k][2][:160],B[k][4][:1])
