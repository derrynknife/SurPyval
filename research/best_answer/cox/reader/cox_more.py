import warnings; import numpy as np, surpyval as sp
from mpmath import mp,mpf,quad,exp,log,inf,linspace
Z=np.array([0,2,2,2,0,2,3,3.])[:,None]; x=np.array([4,7,2,8,1,6,3,5.]); c=np.array([1,1,0,0,0,0,0,0]); sub=np.array([1,1,1,1,1,0,0,0],bool)
for me in("self-prentice","prentice"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: f=sp.CoxPH.fit_case_cohort(x,Z,sub,40,c=c,method=me); print(me,f.maximum,getattr(f,"beta",None),[str(v.message)[:120] for v in w])
        except Exception as e: print(me,type(e).__name__,str(e)[:300])
A=lambda s: sum(s*Z[i,0]-max(s*Z[k,0] for k in range(5) if x[k]>=x[i]) for i in np.flatnonzero(c==0)); print("A(+1),A(-1)",A(1),A(-1),"above the case at 1:",[(x[k],Z[k,0]) for k in range(5) if x[k]>=1 and Z[k,0]>0])
# Theorem 1's formula for exact ties: second derivative by the page against differences (seed 61841)
rng=np.random.default_rng(61841); mp.dps=30
def P(ed,es):
    L=sum(exp(e) for e in es); 
    def U(w):
        t=exp(w)/L; r=exp(w-exp(w))
        for e in ed: r*=-mp.expm1(-exp(e)*t)
        return r
    return quad(U,[-60,-20,-8,-3,0,1,2,3,5])
worst=0
for k in range(12):
    m,q=int(rng.integers(1,4)),int(rng.integers(1,4)); a=[mpf(v) for v in rng.normal(size=m)*1.5]; b=[mpf(v) for v in rng.normal(size=q)*1.5]; va=[mpf(int(v)) for v in rng.integers(-2,3,m)]; vb=[mpf(int(v)) for v in rng.integers(-2,3,q)]
    F=lambda s: log(P([p+s*v for p,v in zip(a,va)],[p+s*v for p,v in zip(b,vb)])); h=mpf('1e-5'); d2=(F(h)-2*F(0)+F(-h))/h**2
    L=sum(exp(e) for e in b); lam=log(L); vbar=sum(exp(e)*v for e,v in zip(b,vb))/L; V=sum(exp(e)*(v-vbar)**2 for e,v in zip(b,vb))/L
    bj=[p-lam for p in a]; bd=[v-vbar for v in va]; p0=P(a,b)
    hp=lambda y:(lambda X:X/mp.expm1(X))(exp(y)); hpp=lambda y:(lambda X:X/mp.expm1(X)*(1-X*exp(X)/mp.expm1(X)))(exp(y))
    def E(g): 
        def r(w):
            q_=exp(w-exp(w))
            for y in bj: q_*=-mp.expm1(-exp(w+y))
            return q_*g(w)
        return quad(r,[-60,-20,-8,-3,0,1,2,3,5])/p0
    f=lambda w:sum(hp(w+y)*d for y,d in zip(bj,bd)); Ef=E(f)
    full=E(lambda w:sum(hpp(w+y)*d*d-hp(w+y)*V for y,d in zip(bj,bd)))+E(lambda w:(f(w)-Ef)**2)
    def bd_(w):
        ps=[-hpp(w+y) for y in bj]; return exp(w)/(exp(w)+sum(ps))*sum(p*d*d for p,d in zip(ps,bd))+V*sum(hp(w+y) for y in bj)
    print(mp.nstr(d2,8),mp.nstr(full,8),"<=",mp.nstr(-E(bd_),8), d2<=-E(bd_)+mpf('1e-7'))
