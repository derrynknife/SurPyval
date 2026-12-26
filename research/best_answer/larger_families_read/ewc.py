# ExpoWeibull at the head: each part of the ceiling alone, against members inside its own region
import sys,time,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._shape_profile import scaled,climb,terms,Shapes
np.seterr(all='ignore'); T0=time.time(); res={}; base=int(sys.argv[1])
def note(k,room,info):
    a=res.setdefault(k,[0,0,np.inf,None]); a[0]+=1; a[1]+=room<-1e-7
    if room<a[2]: a[2]=float(room); a[3]=info
def val(R,lam,rho,a):
    m=len(np.atleast_1d(rho)); t=terms(E.LAW,R,np.full(m,lam)if np.ndim(lam)==0 else lam,np.atleast_1d(rho),np.atleast_1d(a)); return np.where(np.isfinite(t.value)&np.isfinite(t.error)&(t.error<1e-3),t.value-t.error,-np.inf)
s=base; refused=0
while time.time()-T0<50:
    s+=1; rng=np.random.default_rng([12266,s]); N=int(rng.choice([4,12,40,150])); x=np.exp(rng.normal(0,1,N)*rng.choice([.1,.4,1]))
    if rng.random()<.3: x[0]=x.min()*10.**rng.uniform(-3,-.5)
    c=rng.choice([[0],[0,0,1],[0,1,-1,2],[2,2,1],[-1,1,2]][int(rng.integers(0,5))],N); hi=np.where(c==2,x*(1+10.**rng.uniform(-2,.7,N)),x); n=rng.integers(1,7,N); wt=rng.random()<.3
    D=failure_ranges(sp.ExpoWeibull,sp.SurpyvalData(np.column_stack([x,hi]),c,n))
    if not len(D.start) or meeting_time(D) is not None or (D.one_sided and not chance_rises('log',D)): continue
    R=scaled(D.start,D.end,D.weight*(10.**rng.uniform(-1,1,len(D.start)) if wt else 1.)).rows; U=R.units
    st=climb(E.LAW,R,np.zeros(1),np.ones(1),np.zeros(1)); start=(0.,float(st.rho[0]),float(st.a[0]))
    lam=np.unique(np.r_[np.arange(-3,.81,.1),np.arange(0,9,.125),np.arange(9,31,.5)]); S=E._path(R,lam,start,3e-4)
    for w in (2,4,8):
        for nm,kn,ok in (('cells, first bound',E._known_low,lam<=3),('cells, second bound',E._known_high,lam>=0)):
            i=np.flatnonzero(ok)[int(rng.integers(0,w))::w]; C=E._cells(U,Shapes(*(v[i] for v in S)),kn)
            for j in range(1,len(i)):
                if np.isfinite(C[j]): note(nm,C[j]-np.max(S.low[i[j-1]:i[j]+1]),(s,w,float(lam[i[j]])))
            if nm[7]=='f' and np.isfinite(C[0]): note('from mu = 0 to the first',C[0]-max(np.max(S.low[:i[0]+1]),np.max(E._path(R,np.r_[-9,-6,-4,lam[0]],tuple(map(float,(lam[0],S.rho[0],S.a[0]))),3e-4).low)),(s,w))
    ends=np.concatenate([R.x,R.l,R.e]); begins=np.concatenate([R.x,R.r,R.s]); d=begins.max()-ends.min(); first=ends.min()
    for L in (15.,20.,30.):
        i=int(np.searchsorted(lam,L)); B=E._beyond(R,L,float(S.rho[i]),float(S.a[i])); Q=E._costly(R,L)
        if not np.isfinite(B): refused+=1
        far=E._path(R,L*np.array([1.,1.05,1.3,2,4,8]),(L,float(S.rho[i]),float(S.a[i])),3e-4)
        if np.isfinite(B):
            note('beyond e^L, best members',B-np.max(far.low),(s,L)); note('beyond e^L less the best member, <1?',1.-(B-np.max(far.low)),(s,L)) if 0 else None
            for q in range(6): note('beyond e^L, members near',B-np.max(val(R,far.shape[q],far.rho[q]*np.exp(rng.normal(0,.3,20)),far.a[q]+rng.normal(0,2,20))),(s,L))
        # members with a costly row: the row with the earliest end put below -L log L; any rate
        if np.isfinite(Q):
            l=np.repeat(L*np.array([1.,1.1,1.5]),40); h,zm=E._place(l); rho_w=np.exp(rng.uniform(np.log(1e-2),np.log(1e9),120))/d*1.
            low=L*np.log(L)*np.exp(rng.exponential(.3,120)); # w (at l) of the earliest end = -low
            v=val(R,l,rho_w*h/l,(rho_w*first+low)*h/l-h*(np.log(l)-zm)); note('costly row, any rate',Q-np.max(v),(s,L))
print(base,'samples to',s,'beyond not shown',refused)
for k,v in res.items(): print('  %-30s tried %6d broken %4d least room %.3g %s'%(k,*v))
