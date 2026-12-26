import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy.optimize import minimize
from surpyval.univariate.parametric import _generalized_gamma_censored as G
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._shape_profile import terms
warnings.simplefilter('ignore'); np.seterr(all='ignore')
s0=int(sys.argv[1]); C=collections.Counter(); T=time.time(); s=s0; slow=0
while time.time()-T<50:
    rng=np.random.default_rng([6161,s]); s+=1
    N=int(rng.choice([4,6,10,30,100])); x=np.exp(rng.normal(0,1,N)*rng.choice([.1,.5,2])) if rng.random()<.5 else rng.weibull(rng.uniform(.6,5),N)
    if rng.random()<.35: x[0]=x.min()*10.**rng.uniform(-4,-.5)
    if rng.random()<.35: x[-1]=x.max()*10.**rng.uniform(.3,3)
    c=rng.choice([[0],[0,0,1],[0,1,-1,2],[2,2,1],[1,-1]][int(rng.integers(0,5))],N); hi=np.where(c==2,x*(1+10.**rng.uniform(-4,1,N)),x); n=rng.integers(1,4,N)
    d=sp.SurpyvalData(np.column_stack([x,hi]),c,n); r=failure_ranges(sp.GeneralizedGamma,d)
    if not len(r.start) or meeting_time(r) is not None or (r.one_sided and not chance_rises('log',r)): C['settled']+=1; continue
    D=G.scaled(*r); t=time.time(); v=G.exists(D); slow=max(slow,time.time()-t)
    B=max([-np.inf if q is None else q.high for q in (G.cut_off(D.rows,G.GENERALIZED_GAMMA),G.cut_off(D.rows.mirrored(),G.GENERALIZED_GAMMA))]+[G.flat_law(D.rows)])
    f=lambda p:-float(terms(G._LAW,D.rows,np.array([p[0]]),np.array([np.exp(p[1])]),np.array([p[2]])).value[0])
    st=G.climb(G._LAW,D.rows,np.array([0.]),np.array([1.]),np.array([0.])); qs=np.r_[-np.geomspace(60,.02,90),0,np.geomspace(.02,60,90)]
    bv=-np.inf; bp=None
    for rd in range(5):
        cu=(G.cut_off(D.rows,G.GENERALIZED_GAMMA),G.cut_off(D.rows.mirrored(),G.GENERALIZED_GAMMA)) if rd==0 else cu
        if rd==0: a0,b0=G._moved(np.zeros(len(qs)),np.repeat(st.rho,len(qs)),np.repeat(st.a,len(qs)),qs)
        else: a0,b0=G._moved(np.full(len(qs),bp[0]),np.full(len(qs),bp[1]),np.full(len(qs),bp[2]),qs)
        a0,b0=G._near_the_cut(D.rows,qs,a0,b0,cu); pk=G.climb(G._LAW,D.rows,qs,a0,b0,200); vv=np.where(np.isfinite(pk.value),pk.value,-np.inf); i=int(np.argmax(vv))
        if vv[i]>bv: bv=vv[i]; bp=(qs[i],pk.rho[i],pk.a[i])
        w=(qs[min(i+1,len(qs)-1)]-qs[max(i-1,0)])/2 if rd<1 else w/12
        qs=np.linspace(bp[0]-w,bp[0]+w,41)
    best=(-bv,np.array([bp[0],np.log(bp[1]),bp[2]]))
    top=-best[0]; C[v.exists]+=1
    if v.exists is False and top>B+1e-6: print('*** says none, member above the limits by',top-B,'seed',s-1,best[1],v.reason)
    if v.exists:
        Q,l,a=best[1]; P=G.parameters(D,(Q,np.exp(l),a)); t=time.time(); g=G.gap(D,P,1e-6); slow=max(slow,time.time()-t); C['gap' if g is not None else 'no gap']+=1
        for short in (1e-5,1e-3,1e-1):
            u=rng.normal(size=3); lo,h=0,1e-7
            while top+f(best[1]+h*u)<short: h*=2
            for _ in range(40): m=(lo+h)/2; lo,h=(m,h) if top+f(best[1]+m*u)<short else (lo,m)
            z=best[1]+h*u; got=top+f(z)
            if .9*short<got<9*short and G.gap(D,G.parameters(D,(z[0],np.exp(z[1]),z[2])),1e-6) is not None: print('*** proven though short by',got,'seed',s-1); C['FALSE']+=1
            C['off']+=1
print(s0,s-s0,'samples',dict(C),'slowest %.1f s'%slow)
