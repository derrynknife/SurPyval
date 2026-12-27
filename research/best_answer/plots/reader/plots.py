"""Lemma D from its own recursions in fractions; Theorem 27's plans and 'exact for any m'; Theorem 29's (*); 30 and 31's
example by my own numbers. Seeds 99000 on, fixed before the first run."""
import numpy as np
from fractions import Fraction as Fr
r=np.random.default_rng(99000)
# Lemma D: Y_j any strictly falling numbers with Y_1<=n, Y_R>=1
K=dict(NA=1.,KM=1.,mean=1.,blom=1.,hazen=1.,big=1.); AB=dict(mean=(0,1),blom=(Fr(3,8),Fr(1,4)),hazen=(Fr(1,2),0),big=(-3,40))
for _ in range(3000):
    n=int(r.integers(1,80));R=int(r.integers(1,n+1));Y=np.sort(r.choice(np.arange(1,n+1),R,replace=False))[::-1]
    if r.random()<.3: Y=np.arange(R,0,-1)
    H=np.cumsum(1/Y);km=np.cumprod([Fr(int(y)-1,int(y)) for y in Y]);rho=Fr(0);rs=[];step=9
    for y in Y:
        new=rho+Fr(n+1-rho,int(y)+1);step=min(step,new-rho);rho=new;rs.append(rho)
    assert step>=1
    for j in range(1,R+1):
        ps=dict(NA=1-np.exp(-H[j-1]),KM=float(1-km[j-1])); 
        for k,(A,B) in AB.items(): ps[k]=float((rs[j-1]-A)/(n+B))
        for k,p in ps.items():
            if k=='KM' and p==1: continue
            K[k]=min(K[k],p*n/j,(1-p)*R/(R-j+1))
print('Lemma D, least kappa met',{k:round(v,4) for k,v in K.items()})
# Theorem 29 (*): mean of (z-Q(p))^2, n growing; random censoring, normal, and extreme value
from scipy.special import ndtri
for name,Q,Z in(('normal',ndtri,lambda n:r.normal(size=n)),('least extreme',lambda p:np.log(-np.log1p(-p)),lambda n:np.log(r.exponential(size=n)))):
    for cens in(0,1,2):
        out=[]
        for n in(100,10**4,10**6):
            z=Z(n);C=np.full(n,np.inf) if cens==0 else np.full(n,.2) if cens==1 else r.normal(.3,1,n)
            x=np.minimum(z,C);d=z<=C;o=np.argsort(x);d=d[o];x=x[o];Y=n-np.flatnonzero(d);zz=x[d]
            res=[]
            p=1-np.exp(-np.cumsum(1/Y));res.append(np.sum((zz-Q(p))**2)/n)
            p=1-np.cumprod(1-1/Y);k=p<1;res.append(np.sum((zz[k]-Q(p[k]))**2)/n)
            rho=(n+1)*(1-np.cumprod(Y/(Y+1)));res.append(np.sum((zz-Q((rho-.3)/(n+.4)))**2)/n)
            out.append(np.round(res,6).tolist())
        print(name,['complete','end at an age','random'][cens],out)
# Theorem 27: exact for any m: complete, type II, progressive (own simulation), rr=y, Blom-like, u: miss chance j/(m+1)
def fit(z,q): X=z-z.mean(-1,keepdims=True);v=q-q.mean();b=(X*X).sum(-1)/(X@v);return z.mean(-1)-b*q.mean(),b
def draw(N,n,rem):
    y=n;out=[];h=np.zeros(N)
    for k in rem: h=h+r.exponential(size=N)/y;out.append(np.log(h));y-=1+k
    return np.array(out).T
def direct(N,n,rem): # the plan itself, unit by unit
    Zs=np.log(r.exponential(size=(N,n)));alive=np.ones((N,n),bool);out=[]
    for k in rem:
        w=np.where(alive,Zs,np.inf);i=w.argmin(1);out.append(w[np.arange(N),i]);alive[np.arange(N),i]=False
        for _ in range(k):
            t=np.where(alive,r.random((N,n)),-1);i=t.argmax(1);alive[np.arange(N),i]=False
    return np.array(out).T
for name,n,rem in(('complete',4,(0,)*4),('type II',8,(0,)*3),('progressive',10,(2,2,2,0)),('two ages',6,(3,0))):
    Y=[];y=n
    for k in rem: Y.append(y);y-=1+k
    p=1-np.exp(-np.cumsum(1/np.array(Y)));q=np.log(-np.log1p(-p));N=200000;m,j=4,1
    u,b=fit(direct(N,n,rem),q);us,bs=zip(*[fit(draw(N,n,rem),q) for _ in range(m)]);us,bs=np.array(us),np.array(bs)
    z=-1.2;T=(u-z)/b;Ts=(us-z)/bs
    print(name,'chance to miss, wanted',j/(m+1),'b',np.mean(b<np.sort(bs,0)[j-1]).round(4),'quantile',np.mean(T<np.sort(Ts,0)[j-1]).round(4),'se .0009')
# Type I with two units, both failed: mean |Z1-Z2|
for L in(-6.,0.,4.):
    P=-np.expm1(-np.exp(L));w=np.log(-np.log1p(-P*r.random((400000,2))));print('L',L,np.abs(w[:,0]-w[:,1]).mean().round(4))
# Theorem 30 with several points at an age
bad=0
for _ in range(1500):
    x=np.cumsum(r.exponential(size=3)**2+1e-3);k=r.integers(1,4,3);lvl=np.sort(r.normal(size=k.sum()));Yv=lvl;g=np.repeat([0,1,2],k)
    qb=[Yv[g==i].mean() for i in range(3)];rs=(qb[2]-qb[1])/(qb[1]-qb[0]);lim=(x[2]-x[1])/(x[1]-x[0])
    if rs<.12 or abs(np.log(rs/lim))<.02: continue
    off=np.geomspace(1e-80,1e5,15000)*np.ptp(x);X=np.log1p((x-x[0])/off[:,None])[:,g];X=X-X.mean(1,keepdims=True);v=Yv-Yv.mean();c=X@v/np.sqrt((X*X).sum(1)*(v@v))
    t=np.sum((c[1:-1]>c[:-2]+1e-12)&(c[1:-1]>c[2:]+1e-12)); bad+=t!=(rs<lim)
print('Theorem 30 disagreements',bad)
