import json,glob,sys,collections as C
R={t:{r[0]:r for f in glob.glob(f"{sys.argv[1]}/{t}.?") for r in map(json.loads,open(f))} for t in("pk","pkb","pkd")}; A=R["pk"]
bad=lambda r: any(isinstance(v,str) and v.startswith("!") for v in r[1:])
print("errors",C.Counter((t,next(v for v in r[1:] if isinstance(v,str) and v[0]=="!"),r[-2][:70]) for t in R for r in R[t].values() if bad(r)).most_common(12))
print("counts",C.Counter(tuple(r[4][:2]) for r in A.values() if not bad(r)))
print("changed by saving",[(k,r[4],r[5]) for k,r in A.items() if not bad(r) and r[5] is not True][:8])
n=C.Counter()
for k,r in A.items():
    d,b=R["pkd"][k],R["pkb"][k]
    if bad(r)!=bad(d) or not bad(r) and d[1:4]!=r[1:4]: n["dev"]+=1; print("DEV",k,r[1:4],d[1:4])
    if bad(r)!=bad(b) or not bad(r) and (b[4][:2]!=r[4][:2] or b[6]!=r[6] or abs(b[2]-r[2])>1e-6): n["branch"]+=1; print("branch",k,r[1:5],r[6],"|",b[1:5],b[6])
print(n)
