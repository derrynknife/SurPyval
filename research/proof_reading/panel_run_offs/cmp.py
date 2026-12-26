import json,sys,collections
A,B=(json.load(open(f)) for f in sys.argv[1:3]); C=collections.Counter(); X={}; print(sys.argv[1:3],len(A),"time",round(sum(r[6] for r in A)),round(sum(r[6] for r in B)))
for p,q in zip(A,B):
    d=None if p[3] is None or q[3] is None else p[3]-q[3]; k=(p[2],q[2],"" if d is None else "LOWER" if d<-1e-6 else "higher" if d>1e-6 else "same","told" if any("runs off to a limit" in w or "rise together" in w or "gathers at" in w or "run off together" in w for w in q[5]) else "","warned" if q[5] else "silent")
    C[k]+=1; X.setdefault(k,[]).append((p,q))
for k,v in C.most_common(): 
    print(v,k)
    if k[0]!=k[1] or k[2] in("LOWER","higher"):
        for p,q in X[k][:3]: print("     ",p[:5],"->",q[3:6])
