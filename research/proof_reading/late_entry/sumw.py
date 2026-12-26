import json,glob,collections
R=sum((json.load(open(f)) for f in sorted(glob.glob("w?.json"))),[]); print(len(R))
F=[r for r in R if len(r)>5]; print("refused",collections.Counter((r[0],r[1],r[3]) for r in R if len(r)<=5))
print(collections.Counter((r[0],"gap" if r[4] is not None else r[5][:60]) for r in F))
print("slowest",max(r[8] for r in F),"ranges",max(r[7] for r in F))
P=[r for r in F if r[4] is not None]; print("proven",len(P),"my search above the fit by at most",max((r[10]-r[9] for r in P)),"largest gap",max(r[4] for r in P))
for r in P:
    if r[10]>r[9]+r[4]+1e-7: print("ABOVE",r)
for r in F:
    if r[4] is None and "balance" not in r[5]: print(r)
