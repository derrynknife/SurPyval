import sys,time; from count_all import *
seed,N=int(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(seed)
from collections import Counter
tally=Counter(); whys=Counter(); endhi=endlo=0; bad=[]; t0=time.time()
for k in range(N):
    R=rows(rng,k)
    try: cu=curve(R)
    except Exception as e: tally["data refused"]+=1; continue
    if cu is None: tally["no curve"]+=1; continue
    own=Own(cu.opens,cu.start,cu.end,cu.closes,cu.exact,cu.n)
    if not own.h0.any(): tally["no p>l"]+=1; continue
    # ends: smallest B / largest b that the code accepts on a ladder; own slope beyond
    for B in 1.15**np.arange(-10,70):
        if cc.none_above(cu,B):
            _,g,_s=own.best(B*np.geomspace(1,60,60)); endhi+=1
            if np.any(g>1e-12*_s): bad.append((k,"above",B)); 
            break
    for b in 1.3**-np.arange(0,60.):
        if cc.none_below(cu,b):
            _,g,_s=own.best(b*np.geomspace(1e-4,1,60)); endlo+=1
            if np.any(g< -1e-12*_s): bad.append((k,"below",b))
            break
    near=[oc.member_at(cu,t.params)[0] for t in oc.every_peak(cu)]
    r=cc.count(cu,near,400000)
    if r.number is None: whys[r.why]+=1; continue
    lo,hi=cc._first(cu,near)
    b=np.geomspace(lo if lo>0 else 1e-4,hi,6000); _,g,sz=own.best(b)
    s=np.sign(g); down=int(np.sum((s[:-1]>0)&(s[1:]<0)))
    tally[f"count {r.number}, scan {down}"]+=1
    if down!=r.number: bad.append((k,"count",r.number,down))
print(seed,dict(tally),dict(whys),"ends",endhi,endlo,"bad",bad,round(time.time()-t0))
