"""Examples of Corollaries 10 and 11 and the ways of Theorem 18 by my own numbers. Seed 99500 for the last part."""
import numpy as np
from scipy.optimize import minimize,minimize_scalar,linprog
np.seterr(all='ignore'); INF=np.inf
def row(w,mu,b):          # w=(q,s,e,l,r,n) on the log age v; hazard e^{mu+b v}
    q,s,e,l,r,n=w; H=lambda a,c:np.exp(mu)*(np.exp(b*c)*(-np.expm1(-b*(c-a)) if a>-INF else 1))/b if b>0 else np.exp(mu)*(c-a)
    g=lambda x:np.log(-np.expm1(-x)); v=-H(l,s) if s>l else 0.
    if q==0:v+=mu+b*s
    elif e<INF:v+=g(H(s,e))
    if r<INF:v-=g(H(l,r))
    return n*v
def c_(w,b):
    q,s,e,l,r,n=w
    if r==INF:return 0.
    D=lambda a,c:np.exp(b*c)*(-np.expm1(-b*(c-a)) if a>-INF else 1.) if b>0 else c-a
    return n*(np.log((b if b>0 else 1)*np.exp(b*s)/D(l,r)) if q==0 else np.log(D(s,e)/D(l,r)))
def L(R,X,k,b):return sum(row(w,x@k,b) for w,x in zip(R,X))
def top(f,starts):
    B=None
    for s in starts:
        o=minimize(lambda p:-f(p) if np.isfinite(f(p)) else 1e9,s,method='Nelder-Mead',options=dict(maxiter=6000,maxfev=6000,xatol=1e-10,fatol=1e-13))
        if B is None or o.fun<B.fun:B=o
    return -B.fun,B.x
lg=np.log
# Cor 10
r=lg(10);R=[(0,lg(a),lg(a),-INF,r,n) for z in(-1,1) for a,n in((2,5),(4,5))]+[(0,lg(9),lg(9),-INF,r,1)];z=np.array([-1,-1,1,1,0.]);X=np.c_[np.ones(5),z]
def curve(b):
    o=minimize_scalar(lambda u:-sum(row(w,u,b) for w,zz in zip(R,z) if zz==1),bounds=(-b*r-6+lg(b),-b*r+6+lg(b)),method='bounded',options=dict(xatol=1e-11));return -o.fun+sum(c_(w,b) for w,zz in zip(R,z) if zz<1),np.exp(o.x+b*r)/b
o=minimize_scalar(lambda b:-curve(b)[0],bounds=(.2,6),method='bounded',options=dict(xatol=1e-9));print('Cor 10: b',o.x,'L*',-o.fun,'Lambda',curve(o.x)[1],'member',L(R,X,np.array([lg(8*2)-2*r,0.]),2.))
print('  highest',top(lambda p:L(R,X,p[:2],np.exp(p[2])),[(-3.,0,.5),(-6,0,1),(-3,1,0)]))
# Cor 11 one sample
R=[(-1,-INF,lg(2),-INF,INF,10),(1,lg(2),INF,0.,INF,10),(2,lg(2),lg(3),-INF,INF,1)];X=np.ones((3,1))
b=.06;print('Cor 11 one sample',L(R,X,np.array([lg(2.5*b)-b*lg(2)]),b))
for st in((-2.,-3.),(-1.,0.),(0.,1.),(-4,1.5)): print('  climb',top(lambda p:L(R,X,p[:1],np.exp(p[1])),[st]))
print('  ridge over b',[round(-minimize_scalar(lambda u:-L(R,X,np.array([u]),b),bounds=(-40,5),method='bounded',options=dict(xatol=1e-10)).fun,4) for b in(.001,.01,.03,.06,.1,.3,1,3,10,30)])
# with a covariate
R=[(1,lg(32),INF,lg(8),INF,7),(-1,-INF,lg(16),-INF,INF,1),(2,lg(8),lg(32),lg(2),INF,4)];X=np.c_[np.ones(3),[0,1,2.]]
print('covariate',L(R,X,np.array([lg(3)-3*lg(78),2.35]),3.),'highest',top(lambda p:L(R,X,p[:2],np.exp(p[2])),[(-12.,2.35,1.1),(-3,1,0),(-1,.2,-1)]))
# Theorem 18 (a),(b): random rows without exact failures or without a rule; ways by linear programmes with random goals, their limits against members far along them
rg=np.random.default_rng(99500);worst=dict(rare=0,flat=0,steep=0);cnt=dict(rare=0,flat=0,steep=0)
def lp(A,b,Aeq=None,beq=None):
    c=rg.normal(size=2)
    if not len(A): A=None;b=None
    o=linprog(c,A_ub=A,b_ub=b,bounds=(-3,3),method='highs');return o.x if o.status==0 else None
for _ in range(4000):
    m=int(rg.integers(2,6));R=[];ruleonly=rg.random()<.5
    for _ in range(m):
        q=int(rg.choice([1,-1,2] if ruleonly else [0,1,-1,2]));l=-INF if rg.random()<.5 else float(rg.integers(0,2));s=float(rg.integers(2,6));e=s+int(rg.integers(1,3));end=rg.random()<.5
        if q==0:e=s;rr=s+int(rg.integers(0,3)) if end else INF
        elif q==1:rr=s+int(rg.integers(1,4)) if end else INF;e=rr
        elif q==-1:e=s;s=l;rr=e+int(rg.integers(1,3)) if end else INF
        else:rr=e+int(rg.integers(0,3)) if end else INF
        R.append((q,s,e,l,rr,1))
    X=np.c_[np.ones(m),rg.integers(0,3,m)].astype(float)
    if np.linalg.matrix_rank(X)<2:continue
    k=rg.normal(size=2)*.5
    alive=[w[1]>w[3] for w in R];fl=[w[0]!=1 for w in R]
    # rare
    A=[x for x,a in zip(X,alive) if a]+[-x for x,f,w in zip(X,fl,R) if f and w[4]==INF]
    kp=lp(np.array(A).reshape(-1,2),np.zeros(len(A)))
    if kp is not None:
        v=np.round(X@kp,9)
        if np.any(v!=0) and np.min(np.abs(v[v!=0]))>.05:
            b=.8;lim=sum(row(w,x@k,b) if t==0 else c_(w,b) if t<0 else 0. for w,x,t in zip(R,X,v));T=14/np.min(np.abs(v[v!=0]));T=min(T,200/np.abs(v).max())
            got=L(R,X,k+T*kp,b);cnt['rare']+=1;worst['rare']=max(worst['rare'],abs(got-lim))
    # flat
    ok=all(not(w[3]==-INF and a and (w[4]<INF or f)) for w,a,f in zip(R,alive,fl))
    if ok:
        A=[];B=[]
        for w,x,a,f in zip(R,X,alive,fl):
            st=w[3]==-INF
            if a:A.append(-x);B.append(-1. if st else 0.)
            if f and w[4]==INF:A.append(x);B.append(1. if st else 0.)
        th=lp(np.array(A).reshape(-1,2),np.array(B))
        if th is not None:
            d=np.array([x@th-(1. if w[3]==-INF else 0.) for w,x in zip(R,X)]);d=np.round(d,9)
            if not np.any(d!=0) or np.min(np.abs(d[d!=0]))>.3:
                lim=0
                for w,x,t in zip(R,X,d):
                    h=np.exp(x@k)
                    if w[3]==-INF: lim+= (-h if w[0]==1 else np.log(-np.expm1(-h)) if w[4]==INF else 0) if t==0 else 0
                    else: lim+= row(w,x@k,0) if t==0 else c_(w,0) if t>0 else 0
                b=np.exp(-24.);got=L(R,X,k-th*24.,b);cnt['flat']+=1;worst['flat']=max(worst['flat'],abs(got-lim))
    # steep
    if not any(w[0]==0 for w in R):
        A=[];B=[]
        for w,x,a in zip(R,X,alive):
            if a:A.append(-x);B.append(-w[1])
            if w[0]!=1 and w[2]<w[4]:A.append(x);B.append(w[2])
        o=linprog(rg.normal(size=2),A_ub=np.array(A) if A else None,b_ub=np.array(B) if B else None,bounds=(-9,9),method='highs')
        if o.status==0:
            t=np.round(X@o.x,9);gp=[abs(w[1]-u) for w,u,a in zip(R,t,alive) if a]+[abs(w[2]-u) for w,u in zip(R,t) if w[0]!=1 and w[2]<w[4]];gp=[v for v in gp if v>0]
            if not gp or min(gp)>.2:
                lim=0.
                for w,x,u,a in zip(R,X,t,alive):
                    h=np.exp(x@k)
                    if a and w[1]==u:lim-=h
                    if w[0]!=1 and w[2]<w[4] and w[2]==u:lim+=np.log(-np.expm1(-h))
                b=60.;got=L(R,X,k-b*o.x+np.array([np.log(b),0]),b)
                if np.isfinite(got):cnt['steep']+=1;worst['steep']=max(worst['steep'],abs(got-lim))
print('limits along members, how many',cnt,'largest difference',worst)
