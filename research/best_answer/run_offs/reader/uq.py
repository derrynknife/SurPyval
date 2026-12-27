import sys,warnings,numpy as np; sys.path.insert(0,"../wt"); from back import data,L; warnings.simplefilter("ignore"); D=dict(L)
for s,name,u,sh in ((1713,"WPH",1/365.25,0),(1849,"WAFT",1/365.25,0),(1973,"POLL",1,3.),(425,"GumPH",24.,0)):
    k,_=data(s); q=dict(k); q["x"]=np.asarray(k["x"],float)*u
    for w in("tl","tr"):
        if w in q: q[w]=q[w]*u
    q["Z"]=k["Z"]+sh; nf=float(np.sum(k["n"][k["c"]==0]))
    try: m=D[name].fit(**q); print(s,name,m.maximum,-float(m.neg_ll())+nf*np.log(u),m.params)
    except Exception as e: print(s,name,type(e).__name__,str(e)[:300])
