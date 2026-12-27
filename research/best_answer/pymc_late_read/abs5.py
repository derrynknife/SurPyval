import pickle,sys,numpy as np
exec(open("rd/research/best_answer/pymc_late_read/compare.py").read().split("a, b = [")[0])
from collections import defaultdict,Counter
for f in sys.argv[1:]:
    C=defaultdict(Counter); r=pickle.load(open(f,"rb"))
    for k,(w,g) in r.items():
        if not np.all(np.isfinite(w)): C[k[:2]]["no ref"]+=1; continue
        v,s=ok(w,g); C[k[:2]]["value "+("ok" if v else "OFF")]+=1; C[k[:2]]["slope "+("ok" if s else "OFF")]+=1
    n=sum(c["value ok"] for c in C.values()); print(f,len(r),"value ok",n,"off",sum(c["value OFF"] for c in C.values()),"slope ok",sum(c["slope ok"] for c in C.values()),"off",sum(c["slope OFF"] for c in C.values()),"no ref",sum(c["no ref"] for c in C.values()))
    for k,c in C.items():
        if c["value OFF"] or c["slope OFF"]: print("  ",k,dict(c))
