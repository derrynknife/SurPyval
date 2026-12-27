"""weibull_direct_looks.rst: every number of Theorems 3 to 5 at 60 digits. Seed 53160, fixed first."""
import numpy as np, mpmath as mp
mp.mp.dps=60; f=mp.mpf; r=np.random.default_rng(53160)
def sample(t):
    k=int(r.integers(2,9));kind=t%6
    y=np.sort(r.normal(0,1,k)*np.exp(r.normal(0,2)));n=r.integers(1,5,k);R=n.copy()
    if kind in(1,2):R=np.array([r.integers(0,v+1) for v in n]) if kind==1 else np.where(np.arange(k)==r.integers(0,k),1,0)
    if kind==3:n=n*1+0;n[int(r.integers(0,k))]=10**int(r.integers(1,7));R=n.copy()
    if kind==4:y=np.concatenate([[-np.exp(r.uniform(0,6))],np.sort(r.uniform(0,.1,k-1))]);R=n.copy()
    if kind==5:n[int(r.integers(0,k))]=10**int(r.integers(1,4));R=np.zeros(k,int);R[int(r.integers(0,k))]=1
    if R.sum()==0:R[0]=1
    return y,n,R
def S(n,u,b,p): return mp.fsum(int(c)*mp.exp(b*v)*v**p for c,v in zip(n,u))
def inv(c,L):
    "coefficients of the inverse of d + c2 d^2 + ..., by Newton on truncated series (ints of the powers)"
    a=[f(0),f(1)]+[f(0)]*(L-1)
    def mul(p,q):
        o=[f(0)]*(L+1)
        for i,x in enumerate(p):
            if x:
                for j in range(L+1-i): o[i+j]+=x*q[j]
        return o
    for m in range(2,L+1):
        P=a[:];tot=f(0)
        for l in range(2,m+1): P=mul(P,a);tot+=c[l]*P[m]
        a[m]=-tot
    return a
w=dict(c1=0,t3=0,t4=0,M2=9,eta=0,XR=0,used=0,none=0,looks=-9)
for t in range(240):
    y,n,R=sample(t);y=[f(float(v)) for v in y]
    if min(b-a for a,b in zip(y,y[1:]))<f(10)**-9:continue
    N=int(n.sum());rr=int(R.sum());mean=mp.fsum(int(q)*v for q,v in zip(R,y))/rr;u=[v-mean for v in y];M=max(u)
    if M<=f(10)**-40: w['none']+=1;continue
    w['used']+=1;nM=int(n[-1]);B=1+mp.lambertw(f(N-nM)/(mp.e*nM)).real
    G=lambda b:mp.fsum(int(c)*(b*v-1)*mp.exp(b*v) for c,v in zip(n,u))
    lo,hi=1/M,B/M
    w['c1']+=not(G(lo)<0<=G(hi)*(1+f(10)**-40)+f(10)**-40)
    for _ in range(190):
        m=(lo+hi)/2
        if G(m)<0:lo=m
        else:hi=m
    best=(lo+hi)/2;nu=f(N)/rr
    # Theorem 3
    q,d=8,16;j=int(mp.floor(best*q*M));bj=f(j)/(q*M);v=[bj*x for x in u]
    m_=[mp.fsum(int(c)*mp.exp(x)*x**l for c,x in zip(n,v)) for l in range(d+2)]
    P=lambda e:mp.fsum(e**l/mp.factorial(l)*((1+e)*m_[l+1]-m_[l]) for l in range(d+1))
    a,b=f(0),f(1)/j
    if P(b)<0: dl=b
    else:
        for _ in range(180):
            m=(a+b)/2
            if P(m)<=0:a=m
            else:b=m
        dl=a
    w['t3']=max(w['t3'],abs((1+dl)*bj/best-1)/(f(9)/10**16*nu+f(2)/10**30*B))
    w['looks']=max(w['looks'],int(np.ceil(np.log2(max(1,int(mp.ceil(64*B))-64)))-np.ceil(np.log2(max(1,int(mp.ceil(8*B))-8)))))
    # Theorem 4
    Q=int(mp.ceil(64*nu));j=int(mp.floor(best*Q*M));bj=f(j)/(Q*M);L=20;v=[bj*x for x in u];V=bj*M
    D=S(n,u,bj,0);Mo=[mp.fsum(int(c)*mp.exp(x)*x**l for c,x in zip(n,v))/D for l in range(L+2)]
    X=(1-Mo[1])/Mo[2];c=[0,1]+[(Mo[l+1]/mp.factorial(l-1)+Mo[l]/mp.factorial(l-2))/(l*Mo[2]) for l in range(2,L+1)]
    al=inv(c,L);s=f(0);de=best/bj-1
    for l in range(1,L+1):
        s+=al[l]*X**l;w['t4']=max(w['t4'],abs(s-de)/(f('0.21')*f('0.19')**(l+1)))
    w['M2']=min(w['M2'],Mo[2]);T=1/(6*nu*V)
    w['eta']=max(w['eta'],mp.fsum(int(c_)*mp.exp(x)*x*x*((1+T)*mp.exp(T*abs(x))-1) for c_,x in zip(n,v))/D/Mo[2]);w['XR']=max(w['XR'],X/(f('0.525')*T))
print({k:(mp.nstr(v,6) if not isinstance(v,int) else v) for k,v in w.items()})
print('constants',mp.nstr(1/mp.sqrt(34*mp.pi)+f(9)/8*mp.sqrt(18/(2*mp.pi)),6),mp.nstr(f(8)**-17*f('2.01'),5),mp.nstr(f(8)**-17*mp.exp(.125)/mp.factorial(17)*9/8,5),mp.nstr((1.542+f('1.016')*f('1.368'))/64,5),mp.nstr(f(7)/6*mp.exp(f(1)/6)-1,6),mp.nstr((12/(5*mp.e))**2+(18/(5*mp.e))**3,6),mp.nstr(f('0.21')*f('0.19')**21,4))
