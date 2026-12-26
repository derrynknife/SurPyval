import sys,pickle;
from trial import *
seed,count,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
import os
SC=os.environ.get("SCN",",".join(SC)).split(",")
r=np.random.default_rng(seed);res=[];N=list(F)
for k in range(count):
    rows=make(r,SC[k%len(SC)]); 
    if not any(n is None or n>0 for *_,n in rows): continue
    try:d=data(rows)
    except Exception: continue
    for nm in N:
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=F[nm].fit(d);o=(m.maximum,[float(x) for x in m.params],m.maximum_gap)
            except Exception as e:o=(type(e).__name__,str(e),None)
        res.append((SC[k%len(SC)],k,nm,rows,o,len(w),time.time()-t))
pickle.dump(res,open(out,"wb"))
