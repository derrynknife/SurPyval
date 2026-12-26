import sys,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._shape_profile import terms,climb,scaled,flat_law
warnings.simplefilter('ignore'); np.seterr(all='ignore')
s0=int(sys.argv[1]); C=collections.Counter(); T=time.time(); s=s0; slow=0; sm=[]
val=lambda D,p:float(terms(E.LAW,D.rows,np.array([p[0]]),np.array([np.exp(p[1])]),np.array([p[2]])).value[0])
while time.time()-T<50:
    rng=np.random.default_rng([7171,s]); s+=1
    N=int(rng.choice([4,6,10,30,100])); x=np.exp(rng.normal(0,1,N)*rng.choice([.1,.5,2])) if rng.random()<.5 else rng.weibull(rng.uniform(.6,5),N)
    if rng.random()<.35: x[0]=x.min()*10.**rng.uniform(-4,-.5)
    if rng.random()<.35: x[-1]=x.max()*10.**rng.uniform(.3,3)
    c=rng.choice([[0],[0,0,1],[0,1,-1,2],[2,2,1],[1,-1]][int(rng.integers(0,5))],N); hi=np.where(c==2,x*(1+10.**rng.uniform(-4,1,N)),x); n=rng.integers(1,4,N)
    r=failure_ranges(sp.ExpoWeibull,sp.SurpyvalData(np.column_stack([x,hi]),c,n))
    if not len(r.start) or meeting_time(r) is not None or (r.one_sided and not chance_rises('log',r)): C['settled']+=1; continue
    D=scaled(*r); t=time.time(); v=E.exists(D); slow=max(slow,time.time()-t); C[v.exists]+=1
    lam=np.r_[np.arange(-14,8,.25),np.geomspace(8,150,40)]
    st=climb(E.LAW,D.rows,np.zeros(1),np.ones(1),np.array([float(np.mean(np.r_[D.rows.x,D.rows.r,D.rows.l,D.rows.s,D.rows.e]))]))
    q=E._path(D.rows,lam,(0.,float(st.rho[0]),float(st.a[0])),3e-4); i=int(np.argmax(q.low)); top=q.low[i]; P=np.array([q.shape[i],np.log(q.rho[i]),q.a[i]]); w=.3
    for _ in range(6):
        l=np.linspace(P[0]-w,P[0]+w,21); q=E.shapes(E.LAW,D.rows,l,np.full(21,np.exp(P[1])),np.full(21,P[2]),3e-4); i=int(np.argmax(q.low)); w/=8
        if q.low[i]>top: top=q.low[i]; P=np.array([q.shape[i],np.log(q.rho[i]),q.a[i]])
    cu=E.cut_off(D.rows,E.EXPO_WEIBULL); B=max(-np.inf if cu is None else cu.high,flat_law(D.rows))
    if v.exists is False and top>B+1e-6: print('*** none, but a member above the power law by',top-B,'seed',s-1,P)
    if v.exists:
        t=time.time(); g=E.gap(D,E.params(D,(P[0],np.exp(P[1]),P[2])),1e-6); slow=max(slow,time.time()-t); C['gap' if g is not None else 'no gap']+=1
        if g is None: sm.append((s-1,N,round(float(P[0]),2)))
        for short in (1e-5,1e-3,1e-1):
            u=rng.normal(size=3); lo,h=0,1e-7
            while top-val(D,P+h*u)<short: h*=2
            for _ in range(40): m=(lo+h)/2; lo,h=(m,h) if top-val(D,P+m*u)<short else (lo,m)
            z=P+h*u; got=top-val(D,z); C['off']+=1
            if .9*short<got<9*short and E.gap(D,E.params(D,(z[0],np.exp(z[1]),z[2])),1e-6) is not None: print('*** proven though short by',got,'seed',s-1)
print(s0,s-s0,'samples',dict(C),'slowest %.1f s'%slow,'no gap (seed, N, log mu)',sm[:6])
