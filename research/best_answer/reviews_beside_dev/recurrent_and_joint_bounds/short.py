import json,numpy as np,warnings; warnings.simplefilter("ignore"); from scipy.stats import norm
L=lambda f:{json.dumps((d:=json.loads(s))["key"]):d for s in open(f)}
A,B=L("rb/deg_rbb.jl"),L("rb/deg_rb.jl"); o=[]
for i in A:
    if i not in B or isinstance(A[i]["v"],str): continue
    j=json.loads(i)[0]; bd=("two-sided","two-sided","lower","upper")[(j//4)%4]; x,y=norm.ppf(A[i]["v"]),norm.ppf(B[i]["v"]); out=np.array([-1,1]) if bd=="two-sided" else np.array([-1 if bd=="lower" else 1])
    for k,s in enumerate(out):
        v=s*(y[k]-x[k])
        if np.isfinite(v) and v<-7e-8: o.append((float(v),json.loads(i),int(s)))
o.sort(key=lambda q:q[0]); print("ends that are short by more than 7e-8:",len(o)); [print(q) for q in o]; json.dump(o,open("rb/short.json","w"))
