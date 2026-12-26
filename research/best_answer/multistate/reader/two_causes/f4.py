import sys; from note1 import *
L=[([(0,1),(1,2),(0,1),(1,2),(2,3)],"aabbb",[4,1,1,3,3]),([(0,1),(1,2),(1,2),(2,3)],"aabb",[5,1,4,4]),([(0,1),(1,2),(1,2),(2,3)],"aabb",[9,1,9,9]),([(0,1),(1,2),(1,2),(2,3)],"aabb",[6,1,1,8]),([(0,1),(2,3),(1,2),(2,3),(3,4)],"aabbb",[6,1,2,6,6]),([(0,1),(3,4),(1,2),(2,3),(3,4)],"aabbb",[6,1,6,6,1]),([(0,1),(3,4),(1,2),(2,3),(3,4)],"aabbb",[3,1,1,3,6])]
for X,e,n in L:
    try:
        M=sp.ParametricCompetingRisks.fit(X,list(e),c=[2]*len(e),n=n,dist=sp.Weibull); Y=[x for x,k in zip(X,n) for _ in range(k)]; E_=[x for x,k in zip(e,n) for _ in range(k)]
        print(X,e,n,getattr(M,"maximum",""),M.neg_ll(),true(Y,E_,[2]*len(Y),M),[M.models[k].params.round(5).tolist() for k in "ab"],flush=True)
    except Exception as q: print(X,e,n,repr(q)[:90])
