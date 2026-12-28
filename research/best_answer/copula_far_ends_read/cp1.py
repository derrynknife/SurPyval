# interval ends a hair to each side of 1e-10 and 1e-8 (and of 1 less those), other series censored, failed or an interval: beside exact arithmetic. seeds first
import sys,time,warnings,collections,numpy as np; warnings.simplefilter("ignore")
sys.path.insert(0,"."); import surpyval as sp; print(sp.__file__)
from surpyval.tests.multivariate import test_copula_small_windows as T
from surpyval.multivariate.parametric.copula._proof import rows_of
r=np.random.default_rng([147,0]); M=T.MARGINS; C=collections.Counter(); W=collections.defaultdict(float); ex={}; end=time.time()+float(sys.argv[1]); print([ (m.dist.name,m.params) for m in M])
P=[q*(1+s) for q in(1e-10,1e-8) for s in(-1e-3,0,1e-3)]+[1e-12,1e-9]; 
def at(d,p,upper): # the age with p below it, or above it
    lo,hi=1e-300 if M[d].dist.support[0]==0 else -1e3,1e6
    f=(lambda t: float(np.ravel(M[d].sf(t))[0])>p) if upper else (lambda t: float(np.ravel(M[d].ff(t))[0])<p)
    for _ in range(200):
        g=np.sqrt(lo*hi) if lo>0 and hi/lo>4 else (lo+hi)/2; lo,hi=(g,hi) if f(g) else (lo,g)
    return hi
n=0
while time.time()<end:
    name=T.FAMILIES[n%len(T.FAMILIES)]; n+=1; p,q=(float(r.choice(P)) for _ in(0,1)); kind=("low","high","both")[int(r.integers(3))]
    a=at(0,p,False) if kind!="high" else at(0,.4,False); b=at(0,q,True) if kind!="low" else at(0,.6,False)
    o=float(r.choice([at(1,float(r.choice(P)),False),at(1,float(r.choice(P)),True),at(1,.5,False)])); pts=[(a,a,b),(o,.9*o,1.1*o)]; codes=(2,int(r.choice([0,1,-1,2])))
    if r.random()<.3: codes=codes[::-1]; pts=[(at(0,.5,False) if o==at(1,.5,False) else at(0,1e-9,False),)*1+(0,0),(at(1,p,False),at(1,p,False),at(1,.6,False))]; pts[0]=(pts[0][0],.9*pts[0][0],1.1*pts[0][0])
    win=[T.WINDOWS["none"]]*2; par=[] if name[2] is None else [name[2]]
    e=T._exact(name[1],name[2],codes,pts,win,400)
    if not np.isfinite(e): C["no exact"]+=1; continue
    known=np.ones(1,bool); dims=T._prepared(name[0],codes,pts,win)
    with np.errstate(all="ignore"): v=float(name[0]._pair_loglik(par,*dims,known)[0])
    try: cov=rows_of(dims,np.ones(1),False,False) is not None
    except Exception as x: cov=type(x).__name__
    d=abs(v-e)/max(1,abs(e)); lab="known" if known[0] else "said not known"; ok="right (1e-7)" if d<1e-7 else "off"
    C[lab,ok]+=1; W[lab]=max(W[lab],d if known[0] else 0)
    if cov is True and d>1e-6: C["IN THE PROOF BY NUMBERS AND OFF"]+=1
    C["in the proof",cov]+=1
    if d>=1e-7 and known[0]: ex.setdefault(name[1],[]).append((name[2],codes,kind,"p %.4g q %.4g"%(p,q),"other u %.4g"%dims[1-codes.index(2) if codes!=(2,2) else 1]["u"][0],"got",v,"exact",e))
print(n); [print("  ",k,v) for k,v in sorted(C.items(),key=str)]; print("greatest error of a known row",dict(W)); [print(k,len(v),v[:2]) for k,v in ex.items()]
