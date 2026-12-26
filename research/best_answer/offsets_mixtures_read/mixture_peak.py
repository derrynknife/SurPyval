import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy import special as sc
from scipy.optimize import minimize
from surpyval.univariate.parametric._mixture_peak import peak_beside,better_than_one_law
warnings.simplefilter('ignore'); np.seterr(all='ignore')
rng=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); C=collections.Counter(); t0=time.time()
FM={'Weibull':('s',1),'Gumbel':('s',0),'GumbelLEV':('l',0),'Normal':('n',0),'LogNormal':('n',1),'Logistic':('g',0),'LogLogistic':('g',1)}
def ab(f,p):
    return (-p[1]*np.log(p[0]),p[1]) if f in('Weibull','LogLogistic') else (-p[0]/p[1],1/p[1])
def lw(l,z,c):
    if l=='s': e=np.exp(z); return np.where(c==0,z-e,np.where(c==1,-e,np.log(-np.expm1(-e))))
    if l=='l': return lw('s',-z,-c)
    if l=='g': return np.where(c==0,sc.log_expit(z)+sc.log_expit(-z),np.where(c==1,sc.log_expit(-z),sc.log_expit(z)))
    return np.where(c==0,-z*z/2-.5*np.log(2*np.pi),sc.log_ndtr(np.where(c==1,-z,z)))
def LL(f,x,c,n,e,a,b):
    l,o=FM[f]; y=np.log(x) if o else x; e=e-sc.logsumexp(e)
    r=np.stack([e[k]+np.log(b[k])+0*x+(lw(l,a[k]+b[k]*y,c)) if False else e[k]+(c==0)*np.log(b[k])+lw(l,a[k]+b[k]*y,c) for k in range(len(e))])
    return float(sc.logsumexp(r,axis=0)@n-(n[c==0]@y[c==0] if o else 0))
while time.time()-t0<T:
    f=str(rng.choice(list(FM))); m=int(rng.integers(12,90)); u=rng.random(m)<rng.uniform(.3,.7)
    x=np.where(u,rng.weibull(2.,m)*5+1,rng.weibull(4.,m)*30*rng.uniform(.3,2)+1); 
    if rng.random()<.3: x=np.round(x)+1
    c=np.zeros(m,int); q=rng.random(m)
    if rng.random()<.6: c[q<.2]=1; c[q>.93]=-1
    n=np.ones(m,int) if rng.random()<.7 else rng.integers(1,5,m)
    try: z=sp.MixtureModel.fit(x,c=c,n=n,dist=getattr(sp,f),m=2)
    except Exception as e: C['err '+str(e)[:40]]+=1; continue
    d=getattr(sp,f); D=z.data; X,CC,N=D.x.astype(float),D.c,D.n.astype(float)
    def top(w,p):
        A=np.array([ab(f,q) for q in p]); s=np.r_[np.abs(A[:,0])*0+1,A[:,1]]
        v0=np.r_[np.log(w[1:]/w[0]),0,0,np.log(A[:,1])]; yb=np.mean(np.log(X)) if FM[f][1] else X.mean(); m0=A[:,0]+A[:,1]*yb; v0[1:3]=m0
        g=lambda v:LL(f,X,CC,N,np.r_[0,v[0]],v[1:3]-np.exp(v[3:])*yb,np.exp(v[3:]))
        st=g(v0); r=v0
        H=None
        for _ in range(6):   # Newton by differences
            h=1e-4*np.ones(5); G=np.array([(g(r+h[i]*np.eye(5)[i])-g(r-h[i]*np.eye(5)[i]))/2/h[i] for i in range(5)])
            H=np.array([[(g(r+1e-3*(np.eye(5)[i]+np.eye(5)[j]))-g(r+1e-3*(np.eye(5)[i]-np.eye(5)[j]))-g(r-1e-3*(np.eye(5)[i]-np.eye(5)[j]))+g(r-1e-3*(np.eye(5)[i]+np.eye(5)[j])))/4e-6 for j in range(5)] for i in range(5)])
            if np.linalg.eigvalsh(H).max()>=0: return None,st
            q=r-np.linalg.solve(H,G); 
            if g(q)<g(r)-1e-10: break
            r=q
        return g(r),st
    for t in range(4):
        w,p=np.asarray(z.w,float),np.asarray(z.params,float)
        if t:
            s=10.**rng.uniform(-6,-.3); w=w*np.exp(rng.normal(size=2)*s); w/=w.sum(); p=p*np.exp(rng.normal(size=(2,2))*s)
        if t==3: p=np.array([p[0],p[0]*(1+1e-7*rng.random(2))])
        o=peak_beside(d,D,w,p); C[f,['fit','off','off','same'][t],o is not None]+=1
        if o is None: continue
        a,b=top(o.w,o.params); L0=-float(z.neg_ll_of(o.w,o.params))
        if a is None: print('NOT A PEAK?',f,o,x.tolist(),c.tolist(),n.tolist()); continue
        if a-b>o.short_by+1e-8: print('SHORT',a-b,o.short_by,f,x.tolist(),c.tolist(),n.tolist())
        if abs(L0-b)>1e-7*max(1,abs(b)): print('LL',L0,b,f)
    one=d.fit(x,c=c,n=n)
    if one.maximum=='verified':
        for k in(0,1,2,4): r=better_than_one_law(d,D,one.neg_ll()-k*2.2e-16*abs(one.neg_ll())); C['one law beaten by itself',k,r]+=1
print(sys.argv[1]); [print('  ',a,b) for a,b in sorted(C.items(),key=str)]
