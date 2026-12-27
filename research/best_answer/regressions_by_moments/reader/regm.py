# seed 55210, own code
import numpy as np, math
from scipy.special import gamma, digamma
rng=np.random.default_rng(55210)
f=lambda s: math.exp(s)*(math.exp(s)-1-s)
s=.25; ch=[]
for _ in range(5): s=f(s) if s>1e-5 else math.exp(s)*(s*s/2+s**3/6); ch.append(s)
print("chain",ch,"coef",f(.25)/.0625, .7*1.9e-13**2)
G=lambda b:gamma(1+2/b)/gamma(1+1/b)**2-1
print("Weibull means keep",[(b,(1/b**2)/G(b)) for b in(.7,1,2)], "sqrt log N",[math.sqrt(math.log(n)) for n in(20,60,200)], math.sqrt(math.exp(4)-1))
w1=w2=0; steps=[]; worst=0; badt=0; v2=[]
for k in range(3000):
    N=int(rng.integers(3,60)); p=int(rng.integers(1,min(4,N-1))); Z=rng.normal(size=(N,p))*rng.choice([.3,1,4]); 
    if rng.random()<.3: Z[:,0]=rng.random(N)<.3
    U=np.c_[np.ones(N),Z]
    if np.linalg.matrix_rank(U)<p+1: continue
    x=np.exp(Z@rng.normal(size=p)+rng.normal()*3)*rng.weibull(rng.choice([.4,1,3]),N); n=rng.integers(1,4,N)
    Q=lambda t:np.sum(n*(x*np.exp(-U@t)+U@t))
    def look(t):
        r=x*np.exp(-U@t); g=U.T@(n*(1-r)); A=(U*(n*r)[:,None]).T@U; Ai=np.linalg.inv(A); return r,g,A,Ai,math.sqrt(max(g@Ai@g,0)),math.sqrt(np.max(np.einsum('ij,jk,ik->i',U,Ai,U)))
    # start: random, or the page's
    t=np.r_[np.log(np.average(x,weights=n)),np.zeros(p)] if k%2 else rng.normal(size=p+1)*1.5
    path=[]; it=0
    while it<400:
        with np.errstate(all="ignore"):
            try: r,g,A,Ai,lam,K=look(t)
            except Exception: break
        if not np.isfinite(lam*K) or np.linalg.cond(A)>1e12: break
        path.append((t.copy(),lam*K,lam,K,Q(t)))
        if lam*K<1e-9: break
        d=-Ai@g; h=1.; s=lam*K; q0=Q(t)
        while Q(t+h*d)>q0-.25*h*lam**2+1e-12*abs(q0): h/=2
        if h<min(1,1/(2*s))*(1-1e-9): badt+=1; print("h",h,s)
        t=t+h*d; it+=1
    else: print("long",k)
    if not path or path[-1][1]>=1e-9: continue
    steps.append(it); ts=path[-1][0]
    KK=max(q[3] for q in path)
    n4=sum(q[1]>.25 for q in path)
    if n4>64*KK**2*(path[0][4]-path[-1][4])+1: print("count",k)
    for a,b in zip(path,path[1:]):
        if a[1]<=.25 and b[1]>f(a[1])*(1+1e-6)+1e-9: print("quad",k,a[1],b[1])
        if a[1]<1: w1=max(w1,np.max(np.abs(U@(ts-a[0])))/-math.log(1-a[1]))if a[1]>1e-6 else w1
    r=look(ts)[0]; V=np.average((r-1)**2,weights=n)
    if V>=n.sum()-1: print("V")
print("theorem 2 ratio at most 1:",w1,"halvings below bound",badt,"steps median,max",np.median(steps),max(steps),len(steps))
# Theorem 6, 7 units
def F(w): return -np.expm1(-np.exp(w))
