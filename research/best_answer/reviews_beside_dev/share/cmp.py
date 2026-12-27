"""cmp.py DEV NOW [examples]: two versions beside each other, and NOW beside the best share that fails at one age."""
import json,sys,glob,collections as co
def L(t):
    d={}
    for f in sorted(glob.glob(f"{t}_[0-9]*.jsonl")):
        for l in open(f):
            r=json.loads(l)
            if r!=["done"]: d[tuple(r[0])]=r[1:]
    return d
A,B=L(sys.argv[1]),L(sys.argv[2]); m=int(sys.argv[3]) if len(sys.argv)>3 else 5; C=co.Counter(); S=co.defaultdict(list); K=sorted(A.keys()&B.keys())
for k in K:
    a,b=A[k],B[k]; tags=[]
    if "LATE" in(a[1],b[1]): tags.append(f"too long: dev {a[1]=='LATE'}, now {b[1]=='LATE'}")
    elif a[0] is None and b[0] is None: tags.append("refused by both"+("" if a[1:3]==b[1:3] else ", other words"))
    elif b[0] is None: tags.append("NOW REFUSED")
    elif a[0] is None: tags.append("now fitted, "+b[1]+(" silent" if not b[4] else ""))
    else:
        d=b[0]-a[0]; t=1e-6*(1+abs(a[0])*.1); w="LOWER" if d<-t else "higher" if d>t else "level"
        if a[1]!=b[1]: w+=f", {a[1]} -> {b[1]}"
        elif w=="level" and a[:5]==b[:5]: w="same"
        tags.append(w)
        if a[4] and not b[4]: tags.append("(warning gone)")
    if b[0] is not None and b[6] is not None and b[0]<b[6]-1e-5 and not b[4]: tags.append("(NOW silent below the step)")
    if a[0] is not None and a[6] is not None and a[0]<a[6]-1e-5 and not a[4]: tags.append("(dev silent below the step)")
    if b[0] is None and b[6] is not None and a[0] is not None and a[0]>a[6]+1e-5: tags.append("(REFUSED THOUGH ABOVE THE STEP)")
    if b[0] is None and k[4]!="LATE" and "NoFinite" not in b[1] and b[1]!="LATE": tags.append("(other error) "+b[1])
    for w in tags: C[w]+=1; S[w].append(k)
print("compared",len(K),"of",len(A),len(B)); [print("  ",n,w) for w,n in C.most_common()]
print("time",round(sum(A[k][5] for k in K)),round(sum(B[k][5] for k in K)),"slowest now",[(k,B[k][5],A[k][5]) for k in sorted(K,key=lambda k:-B[k][5]+A[k][5])[:4]])
for w in sorted(S):
    if w in("same","level","refused by both","higher"): continue
    print("--",w,len(S[w]),co.Counter((k[0],k[2]) for k in S[w]).most_common(5))
    for k in S[w][:m]: print("    ",k,"| dev",A[k][0],A[k][1],A[k][2][:110],A[k][4][:1],"| now",B[k][0],B[k][1],B[k][2][:150],B[k][4][:1],"p",B[k][3],"step",B[k][6])
