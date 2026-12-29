import pickle,numpy as np
for p in(0,1):
    a,b=(pickle.load(open(f"uw2_{d}_{p}.pkl","rb")) for d in("uw","uwb")); k=[(s,q) for s in a if s in b for q in a[s]]
    print("bounds in both",len(k),"other bits",sum(a[s][q][0]!=b[s][q][0] for s,q in k),"other number of warnings",sum(a[s][q][1]!=b[s][q][1] for s,q in k),"not at the caller's line",sum(not a[s][q][2] for s,q in k),"base",sum(not b[s][q][2] for s,q in k))
    for s,q in k:
        x,y=a[s][q][0],b[s][q][0]
        if x!=y: print("  ",s,q,*((np.frombuffer(z) if isinstance(z,bytes) else z[:300]) for z in(x,y)))
