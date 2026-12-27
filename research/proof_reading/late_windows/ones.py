import json,sys,numpy as np,collections
R=sum((json.load(open(f"o_{k}.json")) for k in range(1,5)),[]); ok=[r for r in R if not isinstance(r[3],str)]; print(len(R),"errors",collections.Counter(r[3] for r in R if isinstance(r[3],str)).most_common(4))
bad=lambda r:not r[3]<1e-8*(1+abs(r[6])+1e-7*r[5]*(r[5]<1e5)) or not r[4]<1e-5
for lo,hi in ((0,300),(300,1e5),(1e5,1e40)): S=[r for r in ok if lo<=r[5]<hi]; print("hazard at the start",lo,hi,"rows",len(S),"bad",sum(map(bad,S)),"inf",sum(not np.isfinite(r[7]) for r in S))
B=[r for r in ok if bad(r)]; print(collections.Counter((r[2][3],r[2][4] is None) for r in B)); 
for r in sorted(B,key=lambda r:-(r[3] if np.isfinite(r[3]) else 1e9))[:14]: print(r[0],["%.4g"%v for v in r[1]],"row",["%.8g"%v if v is not None else None for v in r[2]],"H %.3g"%r[5],"exact %.8g got %.8g"%(r[6],r[7]),"slopes off %.1e"%r[4])
