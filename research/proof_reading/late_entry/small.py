import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from mine import ll,best
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
def go(tag,x,e,c,Z,f=sp.WeibullAH):
    x,e,c,Z=map(np.asarray,(x,e,c,Z)); 
    try: m=f.fit(x*1.,Z=Z*1.,c=c,tl=np.where(e>0,e,-np.inf))
    except Exception as ex: print(tag,type(ex).__name__,str(ex)[:160]); return
    g=C.check_shapes(m); print(tag,m.maximum,"ll",-float(m.neg_ll()),"|",g.gap,g.reason,g.shape)
    rows=C.rows_of(m)
    if not isinstance(rows,str) and rows.e is not None and np.all(rows.e>0):
        r=rows._replace(law=C.NEXT); print("   near l*:",[float(C.log_likelihood(r,s,*(lambda p:(p[0],p[1:]))(C.best_at(r,s))).lo) for s in (0,1e-6,1e-3,.1)])
go("page's example",[1,1,10,10],[.5,.5,1,1],[0,0,1,1],[[0.],[0],[1],[-1]])
go("page's example, e=.01",[1,1,10,10],[.01,.01,1,1],[0,0,1,1],[[0.],[0],[1],[-1]])
go("last unit in no balance",[1,1,10,10,12],[.5,.5,1,1,1],[0,0,1,1,1],[[0.],[0],[1],[-1],[2]]) 
go("last two alone",[1,1,3,10],[.5,.5,1,1],[0,0,1,1],[[0.],[0],[1],[1]])
go("a unit running at its own entry",[1,2,3,5,4],[.5,.5,0,1,4],[0,0,0,1,1],[[0.],[1],[-1],[0],[1]])
go("the same without it",[1,2,3,5],[.5,.5,0,1],[0,0,0,1],[[0.],[1],[-1],[0]])
go("the same, a Gompertz",[1,2,3,5,4],[.5,.5,0,1,4],[0,0,0,1,1],[[0.],[1],[-1],[0],[1]],sp.AH(sp.Gompertz))
