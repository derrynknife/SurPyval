import json,re
R=sum((json.load(open(f"F_pn_{k}.json")) for k in range(4)),[]); json.dump(R,open("F_pn.json","w")); ids={r[0] for r in R}
for t in ("ss","dv"): json.dump([r for r in json.load(open(f"F_{t}.json")) if r[0] in ids],open(f"F_{t}s.json","w"))
print(len(R),"told",sum(r[2]=="no finite maximum" for r in R),"slowest",sorted(round(r[6],1) for r in R)[-5:])
for r in R:
    if r[7]:
        up=re.search(r"log-likelihood ([\d.e+-]+) higher"," ".join(r[5])); lim=r[3]-(float(up.group(1)) if up else 0)
        if r[7][0]<r[3]-1e-5: print(r[0],r[1],"fit",round(r[3],5),"its limit",round(lim,5),"mine",round(r[7][0],5),r[7][1],[float("%.4g"%v) for v in r[7][2]],"ABOVE THE LIMIT" if r[7][0]<lim-1e-3 else "")
