import json,collections,os
for f in ("c2","cs"):
    if not all(os.path.exists(f"{f}_{t}.json") for t in ("pb","wn")): print(f,"missing"); continue
    A,B=json.load(open(f+"_pb.json")),json.load(open(f+"_wn.json")); C=collections.Counter(); S=[]
    for p,q in zip(A,B):
        same=p[2:6]==q[2:6]; C["same to the last digit" if same else f"{p[2]} -> {q[2]}"]+=1
        if not same: S.append((p,q))
    print(f,len(A),C,"time",round(sum(r[6] for r in A)),round(sum(r[6] for r in B)))
    for p,q in S[:6]: print("  ",p[0],p[1],str(p[2:5])[:190],"->",str(q[2:5])[:190])
    json.dump([[p[0],p[1],p[4],q[4],p[7:],p[3],q[3]] for p,q in S if p[3] is not None and q[3] is not None],open(f+"_diff.json","w"))
