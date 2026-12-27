import json
J={k:json.load(open(k+".json")) for k in("new_lo","new_p23","new_p3","dev_p23","dev_p3")}
key=lambda r:(r[0],str(r[1:4]) if r[0]=="ok" else "")
print("== branch: pandas 2 and 3 apart"); n=0
for f in J["new_p3"]:
    k=[key(J[a][f]) for a in("new_lo","new_p23","new_p3")]
    if len(set(k))>1: n+=1; print(f,"\n     2.2.2:",str(J["new_lo"][f])[:170],"\n     2.3.3:",str(J["new_p23"][f])[:170],"\n     3    :",str(J["new_p3"][f])[:170])
print(n)
print("== pandas 3: branch and dev apart"); 
for f in J["new_p3"]:
    if key(J["new_p3"][f])!=key(J["dev_p3"][f]): print(f,str(J["dev_p3"][f])[:160],"->",str(J["new_p3"][f])[:160])
print("== pandas 2: what the branch changes, by what dev on pandas 3 says")
for f in J["new_p3"]:
    if key(J["new_p23"][f])!=key(J["dev_p23"][f]): print("  as 3" if key(J["new_p23"][f])==key(J["dev_p3"][f]) else "  NOT AS 3",f,str(J["dev_p23"][f])[:90],"->",str(J["new_p23"][f])[:120])
