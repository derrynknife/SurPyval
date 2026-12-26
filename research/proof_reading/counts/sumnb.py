import json,collections,sys
A,B=json.load(open(sys.argv[1])),json.load(open(sys.argv[2])); C=collections.Counter(); sad=[]; calls=moved=0
for p,q in zip(A,B):
    C[p[1],q[1],"" if p[2] is None or q[2] is None else ("LOWER" if q[2]<p[2]-1e-7 else "higher" if q[2]>p[2]+1e-7 else "same")]+=1
    for s in q[7]:
        calls+=1; moved+=s[0]!=s[1]
        if min(s[3])<=0 or s[2]<-1e-9 or (s[0]!=s[1] and s[4]>1e-5): sad.append((q[0],s,q[1:4]))
    if q[1]=="verified" and len(q)>8 and q[9]>q[8]+1e-6: print("VERIFIED BUT BEATEN",q)
    if q[1]=="verified" and len(q)>8 and abs(q[8]-q[2])>1e-6*(1+abs(q[2])): print("my ll differs",q[0],q[2],q[8])
    if q[1]=="not proven" and len(q)>8 and q[9]>q[8]+1e-4: print("not proven, mine higher",q[0],q[8],q[9])
[print(v,k) for k,v in C.items()]; print("to_the_top called",calls,"moved",moved,"not a peak / lower / slope left",len(sad)); [print(s) for s in sad[:6]]
print("time old",round(sum(p[6] for p in A),1),"new",round(sum(q[6] for q in B),1),"most extra",sorted(((q[6]-p[6],p[6],q[1],q[0]) for p,q in zip(A,B)),reverse=True)[:5]); print("verified gaps",max((q[4] or 0 for q in B)))
