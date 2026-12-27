import json,numpy as np,collections
a,b=[json.load(open(f"rest/v_{t}.json")) for t in("m3","m4")]; C=collections.Counter(); W=[]
for p,q in zip(a,b):
    if len(p)==5 or len(q)==5: C["error",p[1] if len(p)==5 else "",tuple(p[3:])==tuple(q[3:])]+=1; continue
    v,w=p[4],q[4]; g,h=np.array(p[5]),np.array(q[5])
    if v==w and np.array_equal(g,h,equal_nan=True): C["same"]+=1; continue
    if np.isfinite(v)!=np.isfinite(w) or np.isfinite(g).tolist()!=np.isfinite(h).tolist(): C["finite in one"]+=1; print(p,q[4:]); continue
    if not np.isfinite(v): C["both not finite"]+=1; continue
    e=abs(v-w)/max(1,abs(v)); f=np.nanmax(abs(g-h)/np.maximum(1,abs(g))); C["differ"]+=1; W.append((max(e,f),e,f,p[:5]))
print(C); [print(w) for w in sorted(W,key=lambda t:-t[0])[:8]]
