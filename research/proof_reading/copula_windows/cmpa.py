import json,sys,numpy as np
R=sum((json.load(open(f"{sys.argv[1]}_{k}.json")) for k in range(1,5)),[]); D=json.load(open(sys.argv[2])); er=lambda g,e:abs(g-e)/max(1,abs(e)) if np.isfinite(g) else np.inf
# (a life of which a part not small lies past 1e-10)
cl=[any(not s and v<1.0001e-10 for s,v in zip(r[12],d[2])) for r,d in zip(R,D)]; sm=[any(r[12]) for r in R]
for nm,sel in (("small, nothing past 1e-10 in the other",[s and not c for s,c in zip(sm,cl)]),("small, the other past 1e-10",[s and c for s,c in zip(sm,cl)]),("not small",[not s for s in sm])):
    I=[i for i,q in enumerate(sel) if q]; n=np.array([er(R[i][9],R[i][8]) for i in I]); o=np.array([er(D[i][0],R[i][8]) for i in I]); print(nm,len(I),"over 1e-8: now",np.sum(n>1e-8),"dev",np.sum(o>1e-8),"over .01 now",np.sum(n>.01),"dev",np.sum(o>.01),"worst now %.1e"%n.max(),"WORSE THAN DEV",np.sum((n>1e-8)&(n>2*o)))
    for i,x,y in sorted([(i,x,y) for i,x,y in zip(I,n,o) if x>1e-9 and (nm[-5:]=="other" and "nothing" in nm or x>2*y+1e-9)],key=lambda t:-t[1])[:8]: r=R[i]; print("   now %.1e dev %.1e"%(x,y),r[0],"%.4g"%r[1],r[2],r[3],"exact %.9g got %.9g dev %.9g"%(r[8],r[9],D[i][0]),r[12],[["%.1e"%v if v is not None else None for v in q] for q in r[13]],["%.1e"%v for v in D[i][2]],"dev knew" if D[i][1] else "")
