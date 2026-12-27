"""Moved fits in other units of age and of the covariates (and with these moved): the height, less what the unit makes of it."""
import sys,json,warnings,numpy as np; sys.path.insert(0,"../wt"); from back import data,L; warnings.simplefilter("ignore"); D=dict(L); bad=0;n_=0
keys=[tuple(x) for x in json.load(open("../wt/keys.json"))]
for s,name in keys[int(sys.argv[1])::2]:
    k,_=data(s); base=D[name].fit(**k); h0=-float(base.neg_ll()); nf=float(np.sum(k["n"][k["c"]==0])); o=[]
    for u,cz,sh in ((24.,1,0),(1/365.25,1,0),(1,100.,0),(1,.01,0),(1,1,3.)):
        q=dict(k); q["x"]=np.asarray(k["x"],float)*u
        for w in("tl","tr"):
            if w in q: q[w]=q[w]*u
        q["Z"]=k["Z"]*cz+sh
        try: m=D[name].fit(**q); o.append((m.maximum,round(-float(m.neg_ll())+nf*np.log(u)-h0,5)))
        except Exception as e: o.append((type(e).__name__,0))
    n_+=1; off=[(i,x) for i,x in enumerate(o) if x[0]!=base.maximum or abs(x[1])>1e-4]
    if off: bad+=1; print(s,name,base.maximum,round(h0,4),off,flush=True)
print(n_,"with a difference",bad)
