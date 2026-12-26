import warnings,numpy as np
from surpyval import pooled_rate; from surpyval.recurrent import *
def go(n,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(); s=f"{m.maximum} gap={getattr(m,'maximum_gap',None)} theta={getattr(m,'theta',None)}"
        except Exception as e: s=type(e).__name__+": "+str(e)[:110]
    print(n,"|",s,"|",[str(q.message)[:120] for q in w])
P=lambda e,t:(lambda:pooled_rate(e,t,kind="probability",method="MLE",n_boot=20,random_state=1))
go("all events",P([5,5,5,5],[5]*4)); go("none",P([0]*4,[5]*4)); go("both, one trial each",P([1,0,1,0],[1]*4)); go("both, one with 2",P([1,0,2,0],[1,1,2,1]))
r=np.random.default_rng(6701)
def proc(G,th):
    x,i,c=[],[],[]
    for g in range(G):
        n=r.poisson(5*r.gamma(1/th,th)); x+=[*np.sort(100*r.uniform(size=n)**.8),100]; i+=[g]*(n+1); c+=[0]*n+[1]
    return x,i,c
for f,G in (("gamma",100),("gamma",101),("lognormal",25),("lognormal",26),("inverse_gaussian",8),("inverse_gaussian",9)):
    d=proc(G,.5); go(f"{f} {G}",lambda:CrowAMSAA.fit(*d,frailty=f))
d=proc(30,.5); go("spline late",lambda:SplineNHPP(2).fit(*d,tl=[1.]*len(d[0]),frailty="gamma")); go("spline",lambda:SplineNHPP(2).fit(*d,frailty="gamma"))
go("one item has all, Cox",lambda:RecurrentCoxFrailty.fit([1,2,3,4,5,9,9,9],np.array([[0],[1],[0],[1],[0],[1],[0],[1.]]),i=[0]*6+[1,2],c=[0]*5+[1,1,1]))
