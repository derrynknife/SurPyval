import json,sys,numpy as np; sys.argv=["x"]; exec(open("../wt/thcmp.py").read().split("C=Counter()")[0]); sys.path.insert(0,"../wt"); from three import data
for s in K if False else sorted(m):
    t=(b[s]["lab"],o[s]["lab"],m[s]["lab"])
    if t in (("unverified","no finite maximum","unverified"),("not proven","NoFiniteMaximumError","NoFiniteMaximumError")) or s in(288,388,918,458):
        print("SEED",s,m[s]["m"],{k:np.asarray(v).tolist() for k,v in data(s).items()}); 
        for w,x in (("B",b[s]),("P",o[s]),("M",m[s])): print("  ",w,x["lab"],x.get("ll"),x.get("p"),x.get("msg",""),[q[:230] for q in x.get("w",[])],x.get("ex"))
print("\nrefusals new against B:")
for s in sorted(m):
    if m[s]["lab"]=="NoFiniteMaximumError" and b[s]["lab"]!=m[s]["lab"]: print(s,m[s]["m"],"B",b[s]["lab"],b[s].get("ll"),"|",m[s]["msg"][18:230])
