import sys
from trial import *; from collections import Counter
r=np.random.default_rng(int(sys.argv[1]));C=Counter()
for k in range(int(sys.argv[2])):
    rows=make(r,["exact","count","mixed","few"][k%4]); nm=list(F)[(k//4)%7]
    if not any(n is None or n>0 for *_,n in rows): continue
    T=max(b for _,a,b,_ in rows)
    te=np.r_[np.sort(r.uniform(0,T,4)),T*1.01];ef=r.exponential(5,5)*(r.random(5)>.2)+(0.01 if k%2 else 0)
    cum=np.r_[0,np.cumsum(ef)];tt=np.r_[0,te];E=lambda t:float(np.interp(t,tt,cum));rate=lambda t:ef[min(np.searchsorted(te,t),4)]/np.diff(tt)[min(np.searchsorted(te,t),4)]
    er=[(i,E(a),E(b),n) for i,a,b,n in rows]
    if any(n is None and rate(b)<=0 for _,a,b,n in rows) : continue
    try: 
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always");m=EffortClock(F[nm],(te,ef)).fit(data(rows));tag=m.maximum
    except Exception as e: tag=type(e).__name__
    C[nm,tag]+=1; pn="PL" if nm=="DU" else nm
    try:b=search(pn,er,-7,7,60)
    except Exception as e: C["ref "+type(e).__name__]+=1;continue
    if tag=="NoFiniteMaximumError":
        L=max(list(limit0(pn,er).values())+[P(pn,b[1]*M(10)**q,er) for q in(-5,5)]) if b[1] else mp.inf
        if b[0]>L+M(10)**-7: print("REFUSED?",nm,k,mp.nstr(b[0]-L,5),er)
    elif tag=="verified":
        g=float(b[0]-ll(nm,m.params,er))
        if g>m.maximum_gap+1e-8: print("FALSE",nm,k,g,m.maximum_gap)
print(dict(C))
