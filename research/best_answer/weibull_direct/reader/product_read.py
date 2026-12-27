"""Theorems 6 and 7 of weibull_direct_looks.rst. Seed 53162, fixed first. My own steps, 50 digits."""
import numpy as np, mpmath as mp
mp.mp.dps=50;f=mp.mpf;r=np.random.default_rng(53162);lg=lambda x:mp.log(x)/mp.log(2)
def mom(b,u,n):
    t=max(u);w=[c*mp.exp(b*(x-t)) for c,x in zip(n,u)];Z=mp.fsum(w);a=[mp.fsum(q*x**k for q,x in zip(w,u))/Z for k in(1,2,3)]
    return a[0],a[1]-a[0]**2,a[2]-3*a[1]*a[0]+2*a[0]**3
def fac(b,u,n,H):
    m,k2,k3=mom(b,u,n)
    if m<=0:return b*m,None
    h=mp.log(b*m);g=b*k2/m;d=1+g;e=g+b*b*k3/m-g*g
    return b*m,mp.exp(-(2*h*d/(2*d*d-h*e) if H else h/d))
def setup(y,n,R):
    mean=mp.fsum(int(q)*v for q,v in zip(R,y))/int(sum(R));u=[v-mean for v in y];M=max(u);N=sum(map(int,n));nM=sum(int(c) for c,x in zip(n,u) if x==M)
    return u,[int(c) for c in n],M,1+mp.lambertw(f(N-nM)/(mp.e*nM)).real,f(N)/int(sum(R)),nM,N
def root(u,n,lo,hi):
    for _ in range(170):
        m=(lo+hi)/2
        if m*mom(m,u,n)[0]<1:lo=m
        else:hi=m
    return (lo+hi)/2
def t7(b,u,n,M,B,nu,H):
    l,c=1/M,B/M;last=None;k=0;eps=1/(128*nu*B)
    while 1:
        k+=1;q,F=fac(b,u,n,H);o=abs(q-1)
        if q<=1:l=b
        else:c=b
        if o<=eps:return k
        if F is not None and l<b*F<c and(last is None or o<=last/2):last=o;b*=F
        else:b=mp.sqrt(l*c)
N6=[7e-4,6e-6,4e-10,2e-18];H6=[2e-3,2e-5,2e-11,1e-28];worst=[f(0)]*8;over=[];most=0;cnt=0
for t in range(260):
    k=int(r.integers(2,8));y=[f(float(v)) for v in np.sort(r.normal(0,1,k)*np.exp(r.normal(0,1.5)))];n=r.integers(1,5,k)
    if t%4==1:n[int(r.integers(0,k))]=10**int(r.integers(1,8))
    if t%4==3:n[-1]=10**int(r.integers(1,8))
    R=n.copy()
    if t%4==2:R=np.array([int(r.integers(0,v+1)) for v in n]);R[0]=max(R[0],1)
    u,n,M,B,nu,nM,N=setup(y,n,R)
    if M<=0:continue
    cnt+=1;best=root(u,n,1/M,B/M);Q=int(mp.ceil(128*nu));b0=f(int(mp.floor(best*Q*M)))/(Q*M)
    for H in(0,1):
        b=b0
        for i in range(4):
            b*=fac(b,u,n,H)[1];z=4*H+i;worst[z]=max(worst[z],abs(mp.log(b/best))/(H6 if H else N6)[i])
        bound=3+lg(128*nu*B*B)+lg(max(1,384*nu**2*B**3*mp.log(B)))
        for st in(1/M,B/M,mp.sqrt(B)/M,min((1+mp.log(f(N)/nM))/M,B/M)):
            q=t7(st,u,n,M,B,nu,H);most=max(most,q)
            if q>bound:over.append((n,mp.nstr(bound,4),q))
print('samples',cnt,'| Theorem 6: error over bound, Newton then Halley',[mp.nstr(w,3) for w in worst]);print('Theorem 7: most looks',most,'| above the bound',len(over),over[:4])
u,n,M,B,nu,nM,N=setup([f(0),f(1)],np.array([1,10**6]),np.array([1,10**6]));print('two ages, 1 and 10^6: bound',mp.nstr(3+lg(128*B*B)+lg(384*B**3*mp.log(B)),5),'looks',t7(1/M,u,n,M,B,nu,0))
# the two examples from the plain start
for y,c in(([-10,0,f('0.1')],[1,9998,1]),([-1,0,f('0.05')],[1,398,1])):
    u,n,M,B,nu,nM,N=setup([f(v) for v in y],np.array(c),np.array(c));sd=mp.sqrt(mp.fsum(a*x*x for a,x in zip(n,u))/N)
    for H in(0,1):
        b=min(f('1.28255')/sd,(1+mp.log(f(N)/nM))/M);o=[]
        for _ in range(300):
            o.append(mp.nstr(b*M,4));b*=fac(b,u,n,H)[1]
        print('Halley' if H else 'Newton',o[:6],o[-2:],'best',mp.nstr(root(u,n,1/M,B/M),8))
# running units: from B / M, does a factor lead to a place with m <= 0?
u,n,M,B,nu,nM,N=setup([mp.log(v) for v in (12,25,31,47,60)],np.ones(5,int),np.ones(5,int));b=97/(64*M);print("example",mp.nstr(b*fac(b,u,n,0)[1],9),mp.nstr(b*fac(b,u,n,0)[1]*fac(b*fac(b,u,n,0)[1],u,n,0)[1],13),mp.nstr(b*fac(b,u,n,1)[1],11))
raise SystemExit
for t in range(3000):
    y=[f(0),f(0),f(float(np.exp(r.uniform(-4,0)))),-f(float(np.exp(r.uniform(-4,1.5))))];c=np.array([1,int(10**r.uniform(0,3)),1,int(10**r.uniform(1,7))]);R=c.copy();R[3]=0
    u,n,M,B,nu,nM,N=setup(y,c,R);b=B/M
    for i in range(30):
        q,F=fac(b,u,n,0)
        if F is None: hit+=1;ex=ex or ([mp.nstr(v,4) for v in y],c.tolist(),i);break
        if abs(q-1)<1e-8:break
        b*=F
print('starts at B/M from which Newton came to m <= 0:',hit,'of 3000',ex)
