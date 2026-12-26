"""The integrals, the ceiling at a variance, the end and the whole proof,
against integrals of 30 digits and many climbs."""
import sys, numpy as np, mpmath as mp
from scipy.optimize import minimize
from surpyval.univariate.regression.frailty import _inspected_variance_proof as I
np.seterr(all="ignore"); mp.mp.dps=30; first,last=map(int,sys.argv[1:3])
from collections import Counter
def direct(d,phi,th,fam):
    """log-likelihood without the constant, group by group, in mp"""
    A,B=d.hazards(phi); out=mp.mpf(0); nu=1/mp.mpf(th)
    lb=mp.log(mp.mpf(float(phi[1]))) if d.shaped else 0
    for g in range(d.G):
        i=np.flatnonzero(d.inv==g)
        def f(w):
            u=mp.exp(w); s=mp.mpf(0)
            for j in i:
                a,b,n=mp.mpf(float(A[j]))*u,mp.mpf(float(B[j]))*u,float(d.n[j])
                if d.exact[j]: s+=n*(mp.log(a)-a+lb)
                elif d.running[j]: s-=n*a
                else: s+=n*(-a+mp.log(-mp.expm1(a-b)))
            s+= nu*mp.log(nu)-mp.loggamma(nu)+nu*(w-u) if fam=="gamma" else mp.log(nu/2/mp.pi)/2-nu*w*w/2
            return s
        grid=[mp.mpf(k)/2 for k in range(-1200 if th>5 else -120,60)]
        top=max(grid,key=f); t0=f(top)
        # local scale
        e=mp.mpf('1e-6'); c=-(f(top+e)+f(top-e)-2*t0)/e/e
        h=min(mp.mpf(1)/25,mp.mpf('.12')/mp.sqrt(abs(c)+1)); s=mp.mpf(1);
        for sg in (1,-1):
            k=1
            while True:
                v=f(top+sg*k*h)-t0
                if v<-50: break
                s+=mp.exp(v); k+=1
        out+=t0+mp.log(s*h)
    return float(out)
C=Counter(); worst=[0,0]
for seed in range(first,last):
    rng=np.random.default_rng([seed,77]); fam=("gamma","lognormal")[seed%2]
    G=int(rng.integers(4,9)); size=rng.integers(1,4,G) if seed%3 else np.ones(G,int)*2
    inv=np.repeat(np.arange(G),size); N=inv.size; p=int(rng.integers(0,2))
    Z=rng.normal(size=(N,p)); th=rng.choice([0,.3,1.]); 
    u=np.exp(rng.normal(size=G)*np.sqrt(th))[inv]
    t=(rng.exponential(size=N)/u*np.exp(-(Z.sum(1)*.5)))**(1/1.5)*10.**rng.choice([-6,0,6])
    unit=np.median(t); kind=rng.choice(3,N,p=[.3,.2,.5]); a=unit*rng.choice([.4,.8,1.3,2.],N)
    lo=np.where(kind==0,t,np.where(t<a,0.,a)); hi=np.where(kind==0,t,np.where(t<a,a,np.where((kind==2)&(t<2*a),2*a,np.inf)))
    n=rng.choice([1.,1.,1.,2.],N); d=I.Data(lo,hi,n,Z,inv,True)
    # integrals
    phi=np.r_[rng.normal(),np.exp(rng.normal()*.4),rng.normal(size=p)]
    for th1 in (.02,1.,30.):
        v=d.terms(phi,1/th1,fam)[0]
        if np.isfinite(v):
            r=direct(d,phi,th1,fam) if G<9 else None
            if r is not None: worst[0]=max(worst[0],abs(v-r)/(1+abs(r))); C["integrals"]+=1
        else: C["integral none"]+=1
    # the best fit by climbs
    def nll(q):
        if not q[1]>1e-6 or abs(q[-1])>12: return 1e10
        v=d.terms(q[:-1],np.exp(-q[-1]),fam)[0]; return -v if np.isfinite(v) else 1e10
    ends=[]
    for s in (0,2,4):
        q0=np.r_[rng.normal()*.5,1.,np.zeros(p),[-3,-1,0,1,2][s]]
        for _ in range(2): m=minimize(nll,q0,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=1200)); q0=m.x
        ends.append((m.fun,tuple(m.x)))
    f,q=min(ends); q=np.array(q); phi,th=q[:-1],np.exp(q[-1])
    zero=d.solve(phi,None,fam,np.arange(d.d)); v0=d.terms(zero,None,fam)[0]
    if v0>=-f-1e-9: phi,th,f=zero,0.,-v0
    else: phi=d.solve(phi,1/th,fam,np.arange(d.d)); f=-d.terms(phi,1/th,fam)[0]
    c=I.cover(d,fam,phi,th); C["verified" if c.gap is not None else "better" if c.better is not None else c.reason]+=1
    # what the ceilings say against the climbs
    if c.better is not None and c.better[2]<1e-6: C["odd"]+=1
    # the end: nothing above best below low
    low=I._end(d,fam,phi,-f)
    if low is not None:
        C["end"]+=1
        for nu in (low,low/10,low/1000):
            r=d.solve(phi,nu,fam,np.arange(d.d)); v=d.terms(r,nu,fam)[0]
            if v>-f+1e-9: C["END FAULT"]+=1; print("end",seed,nu,v,-f)
    # near none: a wrong claim there?
    val,top,S=d.top(zero,None,fam,np.arange(d.d))
    nb=I._beside_none(d,fam,zero,top,S,1e-3) if S is not None and np.isfinite(top) else None
    if nb:
        C["beside"]+=1
        for tt in (nb[0],nb[0]/3):
            r=d.solve(zero,1/tt,fam,np.arange(d.d)); v=d.terms(r,1/tt,fam)[0]
            worst[1]=max(worst[1],v-nb[1])
            if v>nb[1]+1e-10: C["BESIDE FAULT"]+=1; print("beside",seed,tt,v,nb)
    # wrong fit must never be verified
    for eps in (1e-2,):
        c2=I.cover(d,fam,phi+eps*np.eye(d.d)[0],max(th*1.1,1e-3))
        fw=d.terms(phi+eps*np.eye(d.d)[0],1/max(th*1.1,1e-3),fam)[0]
        if c2.gap is not None and -f-fw>c2.gap+1e-9: C["WRONG PROVEN"]+=1; print("wrong",seed,c2,-f-fw)
print(first,last,dict(C),"integral rel err %.2g"%worst[0],"beside excess %.2g"%worst[1])
