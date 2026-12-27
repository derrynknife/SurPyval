# normal and logistic law: every limit against members. rows (x,l,s,e,r,n), z = mu + b v
import sys,itertools; from lim import best,steep,rule; import numpy as np
from scipy.special import log_ndtr, log_expit; from scipy.optimize import linprog
from collections import Counter; inf=np.inf
def lsub(a,b): # log(e^a-e^b), a>=b
    return a if b==-inf else (-inf if b>=a else a+np.log(-np.expm1(b-a)))
def lF(law,z): return 0. if z==inf else (-inf if z==-inf else float(log_ndtr(z) if law=='n' else log_expit(z)))
def lP(law,p,q): # log P(p<z<q)
    if p==-inf and q==inf: return 0.
    if p>=q: return -inf
    if p+q>0 or q==inf: p,q=-q,-p
    if q-p<1e-5: 
        m=(p+q)/2; return np.log(q-p)+lf(law,m)
    return lsub(lF(law,q),lF(law,p))
def lf(law,z): return -z*z/2-.5*np.log(2*np.pi) if law=='n' else float(log_expit(z)+log_expit(-z))
def term(law,mu,b,l,s,e,r):
    Z=lambda v: v if abs(v)==inf else mu+b*v
    w=lP(law,Z(l),Z(r))
    a=np.log(b)+lf(law,Z(s)) if s==e else lP(law,Z(s),Z(e))
    v=a-w
    return v if np.isfinite(v) else -1e9
def ll(law,k,b,D): return sum(d[5]*term(law,d[0]@k,b,*d[1:5]) for d in D)
def explaw(H,l,s,e,r): # log share of [s,e] (density if s==e) of e^{-Hv} on [l,r]
    if H<0: return explaw(-H,-r,-e,-s,-l)
    if l==-inf: return 0. if s==-inf else -1e9
    if H==0:
        if r==inf: return 0. if e==inf else -1e9
        return (0. if s==e else np.log(e-s))-np.log(r-l)
    den=0. if r==inf else np.log(-np.expm1(-H*(r-l)))
    if s==e: return np.log(H)-H*(s-l)-den
    return -H*(s-l)+(0. if e==inf else np.log(-np.expm1(-H*(e-s))))-den
def patterns(D,allowed):
    p=len(D[0][0]); out=[]; X=[d[0] for d in D]
    for sg in itertools.product(*allowed):
        Au=[np.r_[-q*x,1.] for x,q in zip(X,sg) if q]; Ae=[np.r_[x,0.] for x,q in zip(X,sg) if not q]
        if not Au: continue
        res=linprog(np.r_[np.zeros(p),-1.],A_ub=Au,b_ub=np.zeros(len(Au)),A_eq=Ae or None,b_eq=np.zeros(len(Ae)) if Ae else None,bounds=[(-1,1)]*p+[(0,1)])
        if res.status==0 and res.x[-1]>1e-7: out.append((sg,res.x[:p]))
    return out
def windowless(d): return d[1]==-inf and d[4]==inf
def flat_out(d): # adds -inf as the law flattens (logistic)
    _,l,s,e,r,n=d
    if windowless(d): return s>-inf and e<inf
    if r==inf: return e<inf
    if l==-inf: return s>-inf
    return False
def binary(law,D,k): return sum(d[5]*(lF(law,-(d[0]@k)) if d[2]>-inf else lF(law,d[0]@k)) for d in D)
def limits(law,D,rng,ns=5):
    p=len(D[0][0]); R=[]; st=lambda q:[rng.normal(0,2,q) for _ in range(ns)]
    if law=='l':
        al=[sorted({-1,0,1}-({1} if d[2]>d[1] and d[1]==-inf else set())-({-1} if (d[3]<d[4] or d[2]==d[3]) and d[4]==inf else set())) for d in D]
        for sg,kp in patterns(D,al):
            def f(t):
                b=np.exp(np.clip(t[p],-20,20)); v=0.
                for q,d in zip(sg,D):
                    if q==0: v+=d[5]*term(law,d[0]@t[:p],b,*d[1:5])
                    elif q>0 and d[1]>-inf or q<0 and d[4]<inf: v+=d[5]*explaw(q*b,*d[1:5])
                return v
            R.append(('tail',sg,)+best(f,st(p+1)))
        if not any(map(flat_out,D)):
            W=[d for d in D if windowless(d)]; c=sum(d[5]*explaw(0.,*d[1:5]) for d in D if not windowless(d))
            R.append(('flat',0)+best(lambda t:c+binary(law,W,t),st(p)))
    else:
        W=[d for d in D if windowless(d)]; O=[d for d in D if not windowless(d)]
        if not any(d[2]>-inf and d[3]<inf for d in W):
            ws=[[-1,0] if d[2]>-inf else [0,1] for d in W]
            for sg in itertools.product(*ws):
                T=[d for d,q in zip(W,sg) if q==0]; M=np.array([d[0] for d in T]).reshape(-1,p)
                # h in the null space of the ties
                if len(T): u,s_,vt=np.linalg.svd(M); N=vt[(s_>1e-9).sum():].T
                else: N=np.eye(p)
                def f(t):
                    h=N@t[:N.shape[1]] if N.shape[1] else np.zeros(p)
                    if any((d[0]@h)*q<=0 for d,q in zip(W,sg) if q): return -1e8
                    return sum(d[5]*explaw(d[0]@h,*d[1:5]) for d in O)
                q=N.shape[1]
                if q==0:
                    if any(sg): continue
                    v=f(np.zeros(0)); 
                    # h=0
                    v=(v,None)
                else:
                    # include h=0 when no strict one is asked for
                    v=best(f,st(q)+[3*rng.normal(0,2,q) for _ in range(ns)])
                    z=f(np.zeros(q)); v=max(v,(z,None),key=lambda a:a[0])
                bb=best(lambda t:binary(law,T,t),st(p))[0] if T else 0.
                R.append(('flat',sg,v[0]+bb,v[1]))
    if rule(D):
        for T,kp in steep(D):
            R.append(('steep',len(T))+((best(lambda t:sum(n*lF(law,d*(x@t)) for x,n,d in T),st(p))) if T else (0.,None)))
    return R
def six_b(D):
    al=[sorted({-1,0,1}-({1} if d[2]>d[1] else set())-({-1} if d[3]<d[4] else set())) for d in D]
    return bool(patterns(D,al))
if __name__=='__main__':
    import time; T0=time.time(); law=sys.argv[1]; seed=int(sys.argv[2]); C=Counter(); j=0
    while time.time()-T0<float(sys.argv[3]):
        j+=1; rng=np.random.default_rng([seed,j]); D=[]; kind=rng.integers(4); EX=rng.integers(0,2)
        for i in range(rng.integers(4,7)):
            z=float(rng.integers(0,3)); g=sorted(rng.choice(np.arange(1,9),4,replace=False)/4.)
            l=g[0] if kind==0 or rng.random()<.5 else -inf; r=g[3] if kind==1 or rng.random()<.5 else inf
            t=rng.integers(EX,4); s,e=[(g[1],)*2,(g[1],r),(l,g[2]),(g[1],g[2])][t]
            D.append((np.array([1.,z]),l,s,e,r,float(rng.integers(1,4))))
        if len({d[0][1] for d in D})<2: C['rank']+=1; continue
        if rule(D) and any(d[2]==d[3] for d in D): C['rule, exact']+=1; continue
        if law=='n' and six_b(D): C['six b']+=1; continue
        L=limits(law,D,rng); Ls=max([a[2] for a in L],default=-inf); top=max(L,key=lambda a:a[2])[0] if L else 'none'
        st=[]
        for _ in range(16):
            b=np.exp(rng.normal(0,1.8)); q=rng.normal(0,1.2,2); st.append(np.r_[-b*q-rng.normal(0,1,2)*(rng.random()<.5)*4/b,np.log(b)])
        m,x=best(lambda t:max(ll(law,t[:2],np.exp(np.clip(t[2],-7,6)),D),-1e8),st)
        far=x[2]<-4 or x[2]>4 or np.abs(np.array([x[0]+1.25*np.exp(x[2]),x[1]])).max()>20
        tag='above' if m>Ls+1e-6 else ('near' if m>Ls-2e-2 else 'below')
        C[top,tag,'far' if far else 'in']+=1
        if (tag=='above' and far) or tag=='below': print(law,seed,j,tag,'far' if far else 'in',m,Ls,x,top,flush=True)
    print(j,C)
