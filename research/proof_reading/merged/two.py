import itertools,collections,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from scipy.optimize import minimize
import surpyval.tests.univariate.parametric.test_two_ages_every_pattern as t
from surpyval.univariate.parametric._maximum_exists import read_data
# the exact answer, against a search over p < q
bad=0
for w in itertools.product((0,1,2),repeat=5):
    if not any(w): continue
    a,b,c,d,e=w
    def f(v):
        p=1/(1+np.exp(-v[0])); q=p+(1-p)/(1+np.exp(-v[1])); g=0
        for k,z in ((a,p),(b,1-p),(c,q),(d,1-q),(e,q-p)):
            if k: g-=k*np.log(max(z,1e-300))
        return g
    o=min((minimize(f,s,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-13,maxiter=4000)) for s in ((0,0),(-3,2),(2,-3))),key=lambda o:o.fun); p=1/(1+np.exp(-o.x[0])); q=p+(1-p)/(1+np.exp(-o.x[1]))
    edge=[]
    for P0,Q0 in ((0,None),(None,1),("=",None)):  # best on the edges
        zs=np.linspace(1e-9,1-1e-9,4001)
        def L(p,q):
            with np.errstate(all="ignore"): return sum(k*np.log(z) if k else 0*z for k,z in ((a,p),(b,1-p),(c,q),(d,1-q),(e,q-p)))
        pp=np.zeros_like(zs) if P0==0 else zs; qq=np.ones_like(zs) if Q0==1 else zs; edge.append(np.nanmax(np.where(np.isfinite(L(pp,qq)),L(pp,qq),-np.inf)))
    inside=-o.fun>max(edge)+1e-6 or t.one_age(*w) and t.best_is_inside(*w)
    if inside!=t.best_is_inside(*w): bad+=1; print("differs",w,-o.fun,edge)
print("patterns where the hand answer differs from the search:",bad)
C=collections.Counter(); ex=[]
for w in itertools.product((0,1,2),repeat=5):
    if not any(w): continue
    A=read_data(sp.Beta4,sp.SurpyvalData(**t.data(w)))
    k="None" if A is None else "few" if A.few else "level" if A.level else "none" if A.refusal else "exists"; C[k,"a=0 or d=0" if w[0]==0 or w[3]==0 else "both"]+=1
    if k=="none" and (w[0]==0 or w[3]==0): ex.append((w,A.refusal[:260],None if A.limit is None else A.limit.log_likelihood))
print(C); print(len(ex)); [print(v) for v in ex[:3]]; [print(v) for v in ex if v[0] in((0,1,0,1,1),(1,1,1,0,1))]
print(sp.Beta4.parameter_names,sp.Beta4.support)
# a Beta4 whose ends are at the ages: is it a member, and how likely?
for w in ((0,1,0,1,1),(0,1,1,1,0),(1,1,1,0,1)):
    d=sp.SurpyvalData(**t.data(w))
    best=min((float(sp.Beta4._neg_ll_func(d,al,be,lo,hi,0,0,1)),(al,be,lo,hi)) for lo in (0,2.,2.999,3.) for hi in (5.,5.001,6,9) for al in (.2,.5,1,2,4) for be in (.2,.5,1,2,4) if np.isfinite(float(sp.Beta4._neg_ll_func(d,al,be,lo,hi,0,0,1))))
    a,b,c,dd,e=w; zs=np.linspace(1e-6,1-1e-6,2001); 
    print(w,"best Beta4 tried",-best[0],best[1])
print("-- windows, weights")
for n in ("ExpoWeibull","GeneralizedGamma","Weibull"):
    for k in (dict(tr=9),dict(tl=1),dict(tl=1,tr=9),dict(w=[1.,2.5])):
        try: m=getattr(sp,n).fit([5.,5],c=[-1,1],**k); print(n,k,m.maximum,m.maximum_exists)
        except Exception as e: print(n,k,type(e).__name__,str(e)[:210])
for k in (dict(fixed={"mu":1.5}),dict(fixed={"beta":2.}),dict(fixed={"beta":2.,"mu":1.5}),dict(tr=9,fixed={"beta":2.,"mu":1.5})):
    try: m=sp.ExpoWeibull.fit([5.,5],c=[-1,1],**k); print(k,m.maximum,m.maximum_exists,-m.neg_ll())
    except Exception as e: print(k,type(e).__name__,str(e)[:210])
