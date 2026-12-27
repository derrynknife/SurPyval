import json,sys,glob,collections as co
L=lambda t:{json.dumps(r[0]):r[1:] for f in glob.glob(f"{t}_[0-9].jsonl") for l in open(f) for r in [json.loads(l)]}
A,B=L(sys.argv[1]),L(sys.argv[2]); C=co.Counter(); S=co.defaultdict(list); ta=tb=0
for k in A.keys()&B.keys():
    a,b=A[k],B[k]; ta+=a[6]; tb+=b[6]
    if a[0] is None or b[0] is None: w="refused by both"+("" if a[1:3]==b[1:3] else " (words)") if a[0] is None and b[0] is None else "NOW REFUSED" if b[0] is None else "now fitted"
    else:
        d=b[0]-a[0]; t=1e-7*(1+abs(a[0])); w="LOWER" if d<-t else "higher" if d>t else "level"
        if a[1]!=b[1]: w+=f" {a[1]}->{b[1]}"
        if a[5]!=b[5]: w+=" warnings %d->%d"%(len(a[5]),len(b[5]))
        sa,sb=a[3],b[3]
        if isinstance(sa,list) and isinstance(sb,list):
            na,nb=[v is None for v in sa],[v is None for v in sb]
            if na!=nb: w+=" SE nan %d->%d"%(sum(na),sum(nb))
            elif any(v is not None and abs(q-v)>1e-3*abs(v)+1e-300 for v,q in zip(sa,sb)): w+=" SE differ"
        elif type(sa)!=type(sb) or sa!=sb: w+=" SE kind %s->%s"%(type(sa).__name__ if isinstance(sa,list) else sa,type(sb).__name__ if isinstance(sb,list) else sb)
    C[w]+=1; S[w].append(k)
print(len(A),len(B),"time",round(ta),round(tb)); [print("  ",n,w) for w,n in C.most_common()]
for w in S:
    if w in("level","refused by both"): continue
    print("--",w,len(S[w]))
    for k in sorted(S[w])[:int(sys.argv[3])]: print("   ",k,"|",[A[k][i] for i in (0,1,2,3,5)],"|",[B[k][i] for i in (0,1,2,3,5)])
