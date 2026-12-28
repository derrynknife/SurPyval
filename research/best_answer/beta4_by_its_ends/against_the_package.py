"""python against_the_package.py 0|1|2: the fits and bounds of today beside these."""
import sys,time,warnings;sys.path.insert(0,sys.path[0]);warnings.simplefilter("ignore")
from bounds import *
import surpyval as sp
which=int(sys.argv[1])
for s in range(which,24,3):
    n=(30,40,60,100,200,400,40,100)[s%8]
    x=2+8*np.random.default_rng([99,s]).beta(*((3,4),(2,2),(5,3))[s%3],n);at=float(np.median(x))
    o,l=peaks(x);t=time.perf_counter()
    try: m=sp.Beta4.fit(x);tf=time.perf_counter()-t;pp=m.params
    except Exception as e: print(s,n,"fit",e);continue
    mine=max(o,key=lambda q:q[2]) if o else None
    line=[s,n,m.maximum,"fit %.2fs"%tf,"nll diff",None if mine is None else round(float(m.neg_ll())+mine[2],9),np.round(pp,3).tolist()]
    if mine:
        b=bounds(x,at,mine);line.append(["%.7f"%q[0] if q[0] else q[1] for q in b])
        t=time.perf_counter()
        try: r=np.ravel(m.cb([at],on="sf",method="lr"));line.append(["%.7f"%v for v in r])
        except Exception as e: line.append(str(e)[:150])
        line.append("lr %.1fs"%(time.perf_counter()-t))
    print(*line,flush=True)
