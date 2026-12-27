import json,sys,glob,collections
def L(t):
    d={}; e=0
    for f in glob.glob(f"rw_{t}_*.jsonl"):
        for l in open(f):
            r=json.loads(l)
            if r=="done": e+=1
            else: d[tuple(r[0])]=r[1:]
    return d,e
(A,a),(B,b)=L(sys.argv[1]),L(sys.argv[2]); print("lines",len(A),len(B),"parts finished",a,b); C=collections.Counter(); S=collections.defaultdict(list)
for k in A.keys()&B.keys():
    p,q=A[k],B[k]
    w="same" if p==q else "NOW ERROR" if q[0] is None and p[0] is not None else "now fitted" if p[0] is None and q[0] is not None else "other error" if q[0] is None else "LOWER" if q[0]<p[0]-1e-5 else "higher" if q[0]>p[0]+1e-5 else "level, label "+p[1]+" -> "+q[1] if p[1]!=q[1] else "level"
    if k[4]=="MPS" and w in("LOWER","higher"): w="MPS "+w
    C[w]+=1; S[w].append((k,p[:2],q[:2]))
print(dict(C)); print("errors by kind, now:",collections.Counter(v[1][:60] for v in B.values() if v[0] is None).most_common(12))
for w in S:
    if w not in("same","level","higher","now fitted"): print("--",w,len(S[w]),collections.Counter((k[1],k[2]) for k,_,_ in S[w]).most_common(6)); [print("   ",*t) for t in sorted(S[w],key=str)[:6]]
