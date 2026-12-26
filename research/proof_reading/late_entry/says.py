"""l* above every member, and the last unit in no balance: does the code say "higher"?"""
import numpy as np
from mine import *
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
def go(tag,x,e,c,Z,n=None):
    x,e,c,Z=(np.asarray(v,float) for v in (x,e,c,Z)); n=np.ones(x.size) if n is None else np.asarray(n,float); rows=C.Rows(x,c==0,n,Z,C.WEIBULL,e); D=(x,e,c,n,Z)
    r=rows._replace(law=C.NEXT); at=lambda R,s:(lambda p:float(C.log_likelihood(R,s,p[0],p[1:]).lo))(C.best_at(R,s))
    top=at(r,0.); print(tag,"l*",round(top,6),"at shapes",[(s,round(at(r if s<=1 else rows,s),5)) for s in (1e-4,.01,.1,.5,1,2,4)])
    print("   the fit at the shape 0.5:",C.ceiling(r,.5,at(r,.5))[:3]); print("   the fit at 0.001:",C.ceiling(r,.001,at(r,.001))[:3],"short by",top-at(r,.001))
go("the page's example",[1,1,10,10],[.5,.5,1,1],[0,0,1,1],[[0],[0],[1],[-1]])
go("and one unit more, seen last",[1,1,10,10,10.5],[.5,.5,1,1,10],[0,0,1,1,1],[[0],[0],[1],[-1],[.1]])
go("covariates of the others 1 only",[1,1,10,10],[.5,.5,1,1],[0,0,1,1],[[0],[0],[1],[1]])
go("the last unit in no balance",[1,1,9,10],[.5,.5,1,1],[0,0,1,1],[[0],[0],[0],[1]],[1,1,20,1])
