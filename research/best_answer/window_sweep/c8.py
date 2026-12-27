from sweep import *
import surpyval as sp
# heights of the four- and five-parameter fits, and bootstrap refits with the same draws
for nm in("Beta4","GeneralizedF"):
    for kind in("L","R"):
        A,B,Z=rows(kind); f=getattr(sp,nm)
        a,b=f.fit(**A),f.fit(**B)
        d=[sp.SurpyvalData(**q) for q in(A,B)]
        def at(m,q):
            try: return float(f.fit(**q,init=list(m.params)).neg_ll())
            except Exception as e: return repr(e)[:80]
        print(nm,kind,"neg_ll coded/interval fit",a.neg_ll(),b.neg_ll(),"params",a.params,b.params,"| refit coded from the interval fit's",at(b,A),"| refit interval from coded",at(a,B),flush=True)
for kind in("L","R"):
    A,B,Z=rows(kind); out=[]
    for q in(A,B):
        m=sp.Weibull.fit(**q); np.random.seed(5)
        out.append(np.asarray(m.param_cb("alpha",method="boot",n_boot=400,seed=5) if 0 else m.cb([2.,4.],on="sf",method="bootstrap",n_boot=300,random_state=5) ))
    print("bootstrap",kind,out[0].ravel(),out[1].ravel(),flush=True)
