import json,glob,sys,collections as C
L=lambda t:{r[0]:r for f in glob.glob(f"{sys.argv[1]}/{t}.[0-3]") for r in map(json.loads,open(f))}
R={t:L(t) for t in ("ns.n","ns.h","nd.n","nd.h")}
for t,v in R.items(): print(t,len(v),dict(C.Counter(r[1] for r in v.values())),"s",round(sum(r[6] for r in v.values())),"longest",max(r[6] for r in v.values()))
for a,b in (("ns.n","ns.h"),("nd.n","nd.h"),("ns.n","nd.n"),("ns.h","nd.h")):
    v=[k for k in R[a] if R[a][k][1]!=R[b][k][1]]; nm=[k for k in R[a] if k not in v and R[a][k][5]!=R[b][k][5]]
    se=[k for k in R[a] if k not in v and [x is None for x in (R[a][k][4] or [])]!=[x is None for x in (R[b][k][4] or [])]]
    ll=[k for k in R[a] if R[a][k][2] is not None and R[b][k][2] is not None and abs(R[a][k][2]-R[b][k][2])>1e-4]
    print("==",a,b,"verdicts",len(v),"named",len(nm),"se known/not",len(se),"likelihood",len(ll))
    for k in v[:14]: print("  V",k,[(R[t][k][1],R[t][k][2] and round(R[t][k][2],5),R[t][k][5]) for t in (a,b)])
    for k in nm[:40]: print("  N",k,R[a][k][5],R[b][k][5],[float("%.3g"%z) for z in R[a][k][3]])
    for k in ll[:8]: print("  L",k,R[a][k][1:3],R[b][k][1:3])
    for k in se[:8]: print("  S",k,R[a][k][4],R[b][k][4])
