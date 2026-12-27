"""weibull_direct_any.rst: Lemmas 1, 2, Theorems 1, 2. Seed 77310, fixed first; my own code, 50 digits."""
import numpy as np, mpmath as mp
mp.mp.dps=50;f=mp.mpf;r=np.random.default_rng(77310);inf=mp.inf
def st(b,p,q):
    "log integral, mean, variance, third central moment of t under e^(bt)"
    if p==-inf:return b*q-mp.log(b),q-1/b,1/b**2,-2/b**3
    x=b*(q-p);e=mp.exp(-x);L=b*q+mp.log(-mp.expm1(-x)/b);m=q-1/b+(q-p)*e/(1-e);h=x/2
    return L,m,(1-(h/mp.sinh(h))**2)/b**2,((q-p)**3/4)*(mp.cosh(h)/mp.sinh(h)**3-1/h**3)
def G(z):
    e=z/mp.expm1(z);A=z+e-1;return mp.log(-mp.expm1(-z)),e,-e*A,e*(A*(z+2*e-1)-z)
def parts(D):
    for s,q,l,c,n in D:
        if s>l:yield 0,l,s,n
        if s==q:yield 3,s,s,n
        elif q!=inf:yield 1,s,q,n
        if c!=inf:yield 2,l,c,n
def look(D,p):
    b,F=p;v=f(0);g=[f(0)]*2;H=[f(0)]*3
    for k,a,q,n in parts(D):
        if k==3:v+=n*(F+b*a);g[0]+=n*a;g[1]+=n;continue
        L,m,V,_=st(b,a,q);z=mp.exp(L+F);h=(-z,)*3 if k==0 else G(z)[:3];sg=-n if k==2 else n
        v+=sg*h[0];g[0]+=sg*h[1]*m;g[1]+=sg*h[1];H[0]+=sg*(h[2]*m*m+h[1]*V);H[1]+=sg*h[2]*m;H[2]+=sg*h[2]
    return v,g,[-x for x in H]
def lam(D,p,J,rho):
    b,F=p;d=J[0]*J[2]-J[1]**2;I=(J[2]/d,-J[1]/d,J[0]/d);be=mp.sqrt(I[0]);lo=b-rho*be
    if lo<=0:return inf
    t=f(0)
    for k,a,q,n in parts(D):
        if k==3:continue
        L,m,_,_=st(b,a,q);V=st(lo,a,q)[2];A=mp.sqrt(I[0]*m*m+2*I[1]*m+I[2])+rho*be**2*V;C=be**2*V;T=be**3*min(q-a,2/lo)*V
        z=mp.exp(L+F);u=z*mp.exp(rho*A);w=z*mp.exp(-rho*A);e=lambda x:x/mp.expm1(x)
        if k==0:t+=n*u*(A**3+3*A*C+T)
        else:
            g2=min(f('.42'),u);g3=min(f('.43'),u)
            if w>=f('1.6'):g2=min(g2,e(w)*w)
            if w>=f('2.9'):g3=min(g3,e(w)*w*w)
            t+=n*(g3*A**3+3*g2*A*C+e(w)*T)
    return t
nm=lambda J,v:mp.sqrt(J[0]*v[0]**2+2*J[1]*v[0]*v[1]+J[2]*v[1]**2)
def step(J,g):
    d=J[0]*J[2]-J[1]**2;return [(J[2]*g[0]-J[1]*g[1])/d,(-J[1]*g[0]+J[0]*g[1])/d]
def data():
    D=[]
    for _ in range(int(r.integers(2,9))):
        t=[f(float(x)) for x in np.sort(r.normal(0,np.exp(r.normal(0,.6)),4))];k=int(r.integers(4));l=t[0] if r.random()<.5 else -inf;c=t[3] if r.random()<.6 else inf
        s,q={0:(t[1],t[1]),1:(t[1],c),2:(l,t[2]),3:(t[1],t[2])}[k];D.append((s,q,l,c,int(10**r.uniform(0,2.5))))
    return D
# Lemmas
bl=f(0)
for _ in range(3000):
    b=f(float(np.exp(r.normal(0,2))));t=f(float(np.exp(r.normal(0,2))));_,_,V,K=st(b,f(0),t);bl=max(bl,abs(K)/(min(t,2/b)*V))
Z=[G(mp.exp(f(x)/500)) for x in range(-6000,2000)]
print('Lemma 1, K over its bound',mp.nstr(bl,8),'| G2, G3 at most',mp.nstr(max(abs(z[2]) for z in Z),6),mp.nstr(max(abs(z[3]) for z in Z),6),flush=True)
# Theorem 2: third slopes in the ball
w2=f(0);n2=0
while n2<250:
    D=data();p=[f(float(np.exp(r.normal(0,.7)))),f(float(r.normal(0,1.5)))];J=look(D,p)[2]
    if not(J[0]>0 and J[0]*J[2]-J[1]**2>f(10)**-12*J[0]*J[2]):continue
    n2+=1;d=J[0]*J[2]-J[1]**2;rho=p[0]/mp.sqrt(J[2]/d)*f(float(r.random()*.7));B=lam(D,p,J,rho)
    for _ in range(5):
        a=[[f(float(x)) for x in r.normal(0,1,2)] for _ in range(2)]
        a=[step([J[0],J[1],J[2]],[J[0]*q[0]+0*q[1],J[2]*q[1]]) for q in a];v,u=[[x/nm(J,q) for x in q] for q in a];R=rho*f(float(r.random()))
        at=[p[i]+R*u[i] for i in(0,1)];h=f(10)**-14
        q=[nm(look(D,[at[i]+s*h*v[i] for i in(0,1)])[2],v) for s in(-1,1)]
        q=[look(D,[at[i]+s*h*v[i] for i in(0,1)])[2] for s in(-1,1)];q=[x[0]*v[0]**2+2*x[1]*v[0]*v[1]+x[2]*v[1]**2 for x in q]
        w2=max(w2,abs(q[1]-q[0])/(2*h)/B)
print('Theorem 2: third slope over Lambda, at most',mp.nstr(w2,5),'on',n2,flush=True)
# Theorem 1: near peaks
E=[f('.295'),f('.044'),f('.0015'),f('1.8e-6'),f('2.5e-12'),f('5e-24')];w1=[f(0)]*6;dd=gain=f(0);ok=no=nop=0
for t in range(400):
    D=data();p=[f(1),f(0)]
    for _ in range(90):   # a climb with halving
        v,g,J=look(D,p);d=J[0]*J[2]-J[1]**2;s=step(J,g) if J[0]>0 and d>0 else [x/(1+abs(g[0])+abs(g[1])) for x in g];a=f(1)
        while a>f(10)**-12 and not(p[0]+a*s[0]>0 and look(D,[p[0]+a*s[0],p[1]+a*s[1]])[0]>=v):a/=2
        p=[p[0]+a*s[0],p[1]+a*s[1]]
        if abs(g[0])+abs(g[1])<f(10)**-35:break
    else:nop+=1;continue
    J=look(D,p)[2]
    if not(J[0]>0 and J[0]*J[2]-J[1]**2>0):nop+=1;continue
    ps=p
    for sc in(.3,.1,.03,.01,.003):
        c=[f(float(x))*f(sc) for x in r.normal(0,1,2)];o=step(J,[mp.sqrt(J[0])*c[0],mp.sqrt(J[2])*c[1]]);q=[ps[0]+o[0],ps[1]+o[1]]
        if q[0]<=0:continue
        v0,g,Jq=look(D,q)
        if not(Jq[0]>0 and Jq[0]*Jq[2]-Jq[1]**2>0):no+=1;continue
        s=step(Jq,g);size=nm(Jq,s);La=lam(D,q,Jq,2*size)
        if La*size>f(1)/4:no+=1;continue
        ok+=1;dis=nm(Jq,[ps[0]-q[0],ps[1]-q[1]]);dd=max(dd,dis/size);gain=max(gain,(look(D,ps)[0]-v0)/(size**2/(2*(1-2*La*size))))
        x=q
        for i in range(6):
            e=La*nm(Jq,[x[0]-ps[0],x[1]-ps[1]]);w1[i]=max(w1[i],e/E[i]);_,g,Jx=look(D,x);s=step(Jx,g);x=[x[0]+s[0],x[1]+s[1]]
print('Theorem 1: places that pass',ok,'that do not',no,'| no peak inside',nop,'| |p*-p0|/|s| at most',mp.nstr(dd,5),'(1.18) | gain over its bound',mp.nstr(gain,5),'| e_i over the page',[mp.nstr(x,3) for x in w1])
