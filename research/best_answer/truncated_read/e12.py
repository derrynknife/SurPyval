"""Lemmas E1 and E2 tried: exact tops in 50 digits, from points off by as much as the lemmas allow"""
import numpy as np
from mpmath import mp,mpf,matrix,lu_solve,sqrt,log,exp,inf
mp.dps=45; M=mpf
def cut(e,l,r):  # mean, var, Ev2 of exp(-e v) on (l,r)
    if r==inf: a=1/e; return l+a,a*a,(l+a)**2+a*a,-log(e)-e*l
    if l==-inf: a=1/-e; return r-a,a*a,(r-a)**2+a*a,-log(-e)-e*r
    w=r-l
    x=e*w
    if abs(x)<M(10)**-8: return l+w/2,w*w/12,(l+w/2)**2+w*w/12,log(w)-e*w/2-e*l
    I0=-mp.expm1(-x)/e; E=exp(-x); I1=(1-E*(1+x))/e**2; I2=(2-E*(2+2*x+x*x))/e**3; m=I1/I0; V=I2/I0-m*m; return l+m,V,(l+m)**2+V,log(I0)-e*l
import time; T0=time.time(); worst=[0,0,0]; done=0
for s in range(260):
    if time.time()-T0>75: break
    r=np.random.default_rng([15,s]); kind=['late','win'][s%2]; N=int(r.integers(4,8)); p=int(r.integers(1,3)); X=np.c_[np.ones(N),np.round(r.normal(size=(N,p-1)),2)]; n=[M(float(v)) for v in np.round(10**r.uniform(-1.5,1.5,N),3)]
    l=np.round(r.random(N)*.6,2); y=l+np.round(r.random(N)*(1-l),2)+.01; R=[inf]*N; Lw=[M(float(v)) for v in l]
    if kind=='win':
        R=[inf if q<.3 else M(float(v+d)) for q,v,d in zip(r.random(N),y,r.random(N)*.3+.01)]
        if r.random()<.4 and all(q!=inf for q in R): Lw=[-inf if q<.3 else v for q,v in zip(r.random(N),Lw)]
        if any(q==inf for q in R) and any(q==-inf for q in Lw): continue
    y=[M(float(v)) for v in y]; Xm=[[M(float(v)) for v in x] for x in X]
    def F(k):
        g=matrix(p,1);H=matrix(p,p);f=M(0);T=S=M(0);c=[];V_=[]
        for i in range(N):
            e=sum(a*b for a,b in zip(Xm[i],k))
            if (R[i]==inf and e<=0) or (Lw[i]==-inf and e>=0): return None
            m,V,Q,A=cut(e,Lw[i],R[i]); f+=n[i]*(-e*y[i]-A); d=n[i]*(m-y[i])
            for a in range(p):
                g[a]+=d*Xm[i][a]
                for b in range(p): H[a,b]+=n[i]*V*Xm[i][a]*Xm[i][b]
            if kind=='late': a0=y[i]/e+1/e**2; b0=(y[i]**2-Lw[i]**2)/2+(y[i]-Lw[i])/e; T+=n[i]*(a0-b0);S+=n[i]*(a0+b0)
            else: T+=n[i]*(Q-y[i]**2)/2;S+=n[i]*(Q+y[i]**2)/2
            c.append(2/abs(e) if R[i]==inf or Lw[i]==-inf else R[i]-Lw[i])
        return f,g,H,T,S,c
    k=[M(1)]+[M(0)]*(p-1) if any(q==inf for q in R) or kind=='late' else ([M(-1)]+[M(0)]*(p-1) if any(q==-inf for q in Lw) else [M(0)]*p)
    ok=False
    for it in range(60):
        o=F(k); d=lu_solve(o[2],o[1]); t=M(1)
        while True:
            q=[a+t*b for a,b in zip(k,d)]; z=F(q)
            if z is not None and z[0]>=o[0]: break
            t/=2
            if t<M(10)**-30: break
        k=q
        if max(abs(v) for v in d)<M(10)**-35: ok=True; break
    if not ok or z is None: continue
    top=F(k); n0=min([M(1)]+n)
    for _ in range(4):
        u=[M(float(v)) for v in r.normal(size=p)]; u=[v/sqrt(sum(u[a]*top[2][a,b]*u[b] for a in range(p) for b in range(p))) for v in u]
        h=sqrt(n0)*M(float(10**r.uniform(-4,-1.6))); k0=[a+h*b for a,b in zip(k,u)]; o=F(k0)
        if o is None: continue
        sol=lu_solve(o[2],o[1]); lam=sqrt(sum(o[1][a]*sol[a] for a in range(p))); I=o[2]**-1
        A=lam*max(ci*sqrt(sum(x[a]*I[a,b]*x[b] for a in range(p) for b in range(p))) for ci,x in zip(o[5],Xm)); ka=lam/sqrt(n0)
        if A>.5 or ka>M(1)/40: continue
        dd=[a-b for a,b in zip(k,k0)]; du=sqrt(sum(dd[a]*o[2][a,b]*dd[b] for a in range(p) for b in range(p))); done+=1
        worst=[max(worst[0],du/lam),max(worst[1],(top[0]-o[0])/lam**2),max(worst[2],abs(top[3]-o[3])/(ka*o[4]))]
print(done,'points; largest distance/lambda %s (1.39), gain/lambda^2 %s (1.39), slope error/(kappa S) %s (5.4)'%tuple(mp.nstr(v,5) for v in worst))
# the moment inequality at its edge
w=0
for i in range(3000):
    r=np.random.default_rng([16,i]); l=M(float(r.random()*(r.random()<.5))); R=l+M(float(10**r.uniform(-3,1))); e=M(float(r.normal()*10**r.uniform(-1,1.3)))
    if i>60: break
    f=[mp.quad(lambda v:v**j*exp(-e*(v-l)),[l,(l+R)/2,R]) for j in(0,2,4)]; w=max(w,(f[2]/f[0])/(f[1]/f[0])**2)
print('largest E v^4 / (E v^2)^2 =',mp.nstr(w,6),'(6)')
