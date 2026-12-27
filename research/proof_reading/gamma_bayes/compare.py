import json,glob,sys,collections
def load(t): return {r[0]:r for f in glob.glob(f"{sys.argv[1]}/{t}.[0-3]") for r in map(json.loads,open(f))}
A,B=load(sys.argv[2]),load(sys.argv[3]); n=collections.Counter()
for k in A:
    a,b=A[k],B.get(k); 
    if b is None: print("missing",k); continue
    if (a[1] is None)!=(b[1] is None): kind="FIT/NOFIT"
    elif a[1] is None: kind="both refuse" if a[2]==b[2] else "REFUSAL WORDS"
    else:
        d=max(abs(p-q)/(abs(q)+1e-9) for p,q in zip(a[1],b[1])); kind="same" if d<1e-6 else "near<1e-3" if d<1e-3 else "MOVED %.1g"%d
    wk="" if a[3]==b[3] else " WARN differ"
    n[kind.split()[0]+wk]+=1
    if kind[0].isupper() or wk:
        print(k,kind,wk,"\n   A",str(a[1])[:110],a[2][:330],[z[:260] for z in a[3] if z not in b[3]],"\n   B",str(b[1])[:110],b[2][:330],[z[:260] for z in b[3] if z not in a[3]])
print(n,"seconds",sum(r[4] for r in A.values()),sum(r[4] for r in B.values()))
