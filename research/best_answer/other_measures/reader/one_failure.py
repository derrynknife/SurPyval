import pickle,warnings,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import spacings_proof as s
np.seterr(all="ignore")
def go(lbl,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(); print(lbl,m.gamma,m.params,[str(i.message)[:200] for i in w])
        except Exception as e: print(lbl,repr(e)[:130])
for x,c in (([5.],[0]),([5.,5.],[0,1]),([5.,5.],[0,-1])):
    r=s.spacings_of(x,c,np.ones(len(x))); P=s.pose(sp.Normal,r,False,{})
    # every slope b with the same chance at 5: the same measure
    q={1:0.,2:-.430727299295 if 1 in c else .430727299295}[len(x)]
    print(x,c,s.best_exists(sp.Normal,r),"measure at b=.1,1,10:",[round(P.at(np.array([q,b]))[0],9) for b in (.1,1,10)])
    go("  fit",lambda:sp.Normal.fit(x,c=c,how="MPS")); go("  fixed sigma",lambda:sp.Normal.fit(x,c=c,how="MPS",fixed={"sigma":1.}))
    print("  exists, sigma held:",s.best_exists(sp.Normal,r,False,{1:1.})[0])
