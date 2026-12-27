import json,collections,numpy as np
A,B,C=(json.load(open(f"o_{t}.json")) for t in ("ma","mb","cw")); ct=collections.Counter; print(len(C))
print("no maximum: before",ct(r[3] for r in A)); print("  faulty merge",ct(r[3] for r in B)); print("  now",ct(r[3] for r in C)); print("differs from before:",[(a[0],a[3],c[3]) for a,c in zip(A,C) if a[3]!=c[3]][:9])
print("exists before -> now",ct((str(a[4]),str(c[4])) for a,c in zip(A,C))); pr=lambda r:r[5][1] is not None if isinstance(r[5],list) else str(r[5])[:60]; print("top proven before -> now",ct((pr(a),pr(c)) for a,c in zip(A,C)))
bad=[]; bt=[]; inf=0
G=lambda n:np.arange(1)
for r in C:
    L=np.array(r[6]); m=L.max()
    if r[3] and not str(r[3]).startswith("error"):
        e=L[-1] if (r[3][-1]=="+")==(r[2] not in(90,270)) else L[0]
        if not e>=m-1e-6: bad.append((r[0],r[1],r[2],r[3],"at the end",float(e),"highest",float(m)))
    if r[7] is not None and not r[7]>=m-1.1e-6: bt.append((r[0],r[1],r[2],r[5],r[7],float(m)))
print("said to run off, but higher elsewhere:",len(bad),bad[:6]); print("proven top, but higher elsewhere:",len(bt),bt[:6])
b0=[(r[0],r[1],r[2],r[5],r[7],max(c[6])) for r,c in zip(A,C) if r[7] is not None and not isinstance(r[5],str)]; print("proven before",len(b0))
