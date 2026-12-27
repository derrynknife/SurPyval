"""Theorem 5 at 80 digits, and Theorem 3 in doubles. Seed 53161, fixed first."""
import sys,numpy as np, mpmath as mp
sys.path.insert(0,sys.argv[1]);import direct
r=np.random.default_rng(53161)
# doubles: one unit at the greatest age, many below, by counts
worst=[]
def ref(u,n,b):
    mp.mp.dps=50;u=[mp.mpf(float(x)) for x in u];n=[mp.mpf(int(x)) for x in n];m=mp.fsum(a*b_ for a,b_ in zip(n,u))/mp.fsum(n);u=[x-m for x in u];b=mp.mpf(b)
    for _ in range(4):
        w=[c*mp.exp(b*x) for c,x in zip(n,u)];p=mp.fsum(a*(b*x-1) for a,x in zip(w,u));q=b*mp.fsum(a*x*x for a,x in zip(w,u));b-=p/q
    return b
for t in range(300):
    k=int(r.integers(2,30));y=np.log(r.weibull(1.,k))*np.exp(r.normal());n=np.ones(k);n[np.argsort(y)[:-1]]=np.round(np.exp(r.uniform(0,np.log(10.**(1+t%6)),k-1)))
    b=direct.shape(y,n);worst.append((abs(float(b/ref(y,n,b)-1)),t%6))
print('Theorem 3 in doubles, largest error by size of the counts',[f"{max(e for e,g in worst if g==i):.1e}" for i in range(6)],flush=True)
mp.mp.dps=80;f=mp.mpf;L=60
def mul(p,q):
    o=[f(0)]*(L+1)
    for i,x in enumerate(p):
        if x:
            for j in range(L+1-i):o[i+j]+=x*q[j]
    return o
def log(p):
    o=[f(0)]*(L+1);o[0]=mp.log(p[0])
    for i in range(1,L+1):o[i]=(p[i]-mp.fsum(j*o[j]*p[i-j] for j in range(1,i))/i)/p[0]
    return o
def run(u,n,fail,fac):
    mu=mp.fsum(f(c)*x for c,x in zip(fail,u))/mp.fsum(fail);u=[x-mu for x in u]
    g=lambda b:mp.fsum(c*(b*x-1)*mp.exp(b*x) for c,x in zip(n,u))
    M=max(u);b,hi=1/M,(2+mp.log(sum(n)))/M
    for _ in range(280):
        m=(b+hi)/2
        if g(m)<0:b=m
        else:hi=m
    b0=b*fac
    # b = b0 e^s; series in s of e^{b u} through exp of a series
    es=[1/mp.factorial(i) for i in range(L+1)];num=[f(0)]*(L+1);den=[f(0)]*(L+1)
    for c,x in zip(n,u):
        z=[b0*x*e for e in es];o=[f(0)]*(L+1);o[0]=mp.exp(z[0])
        for i in range(1,L+1):o[i]=mp.fsum(j*z[j]*o[i-j] for j in range(1,i+1))/i
        den=[a+c*e for a,e in zip(den,o)];num=[a+c*e for a,e in zip(num,mul(z,o))]
    if num[0]<=0:return None
    h=[a-e for a,e in zip(log(num),log(den))];H=h[0]
    # inverse about H: s = sum d_l (y-H)^l ; by dy/ds = h'(s): iterate Newton: s <- s - (h(s)-y)/h'(s)
    d=[f(0)]*(L+1);d[1]=1/h[1];need=1
    pw=None
    def comp(co,q):
        o=[f(0)]*(L+1)
        for c in co[::-1]:o=mul(o,q);o[0]+=c
        return o
    dh=[(i+1)*h[i+1] for i in range(L)]+[f(0)]
    def div(p,q):
        o=[f(0)]*(L+1)
        for i in range(L+1):o[i]=(p[i]-mp.fsum(o[j]*q[i-j] for j in range(i)))/q[0]
        return o
    for _ in range(6):
        v=comp(h,d);v[0]-=H;v[1]-=1;e=div(v,comp(dh,d));d=[a-q for a,q in zip(d,e)]
    out=[]
    for a in(1,3,10,30):
        G=1-mp.exp(-a);w=[f(0)]+[G**i/(a*i) for i in range(1,L+1)]
        bl=comp(d,[-H*x for x in w]);s=f(0);er=[]
        for x in range(1,L+1):
            s+=bl[x]
            if x in(10,30,60):er.append(mp.nstr(abs(s-mp.log(1/f(fac))),2))
        out.append((a,er))
    return out
for t in range(6):
    k=int(r.integers(2,7));u=[f(float(x)) for x in np.log(r.weibull(1.,k))];n=[1]*k;fail=n
    if t>=4:fail=[int(i<max(1,k//2)) for i in range(k)]
    for fac in('0.2','4'):
        if max(u)<=mp.fsum(c*x for c,x in zip(fail,u))/sum(fail):print(k,'no best');continue
        print(k,'running' if t>=4 else 'complete','b0/b*',fac,run(u,n,fail,f(fac)),flush=True)
