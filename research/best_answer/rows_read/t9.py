src=open("t5.py").read(); exec(src[:src.index("# (c) the page")]); exec(src[src.index("def rnd"):src.index("for alg in")])
from scipy.optimize import minimize
x,c,n,tl,tr=rnd(46,1); print("x",x.tolist(),"c",c.tolist(),"n",n.tolist(),"tl",tl.tolist(),"tr",tr.tolist())
B=np.unique(np.r_[x.ravel(),tl[np.isfinite(tl)],tr[np.isfinite(tr)]]); 
# masses: an atom at each exact age, a piece (b_k,b_k+1) in between, before the first and after the last
cells=[]; 
for k,b in enumerate(B): cells+= [("in",(-inf if k==0 else B[k-1]),b),("at",b,b)]
cells.append(("in",B[-1],inf))
def member(lo,hi,exact): return np.array([(q[0]=="at" and (q[1]==lo if exact else lo<q[1]<=hi)) or (q[0]=="in" and not exact and lo<=q[1] and q[2]<=hi) for q in cells])
A=[];V=[]
for (a,b),f,l,r in zip(x,c,tl,tr):
    A.append(member(a,b,f==0) if f in(0,2) else (member(a,r,False) if f==1 else member(l,b,False))); V.append(member(l,r,False))
A=np.array(A,float);V=np.array(V,float)
ll=lambda p:float(np.sum(n*(np.log(np.maximum(A@p,1e-300))-np.log(np.maximum(V@p,1e-300)))))
def of(m):   # masses of a fit from its steps
    R=dict(); s=1.; p=np.zeros(len(cells)); X=np.asarray(m.x); Rr=np.asarray(m.R); prev=1.; seen=set()
    for u,v in zip(X,Rr):
        # first copy of an age: up to just before it; second: the atom
        k=cells.index(("at",u,u)); j=k if u in seen or list(X).count(u)==1 and np.any((x[:,0]==u)&(c==0)) else k-1; p[j]+=prev-v; prev=v; seen.add(u)
    p[-1]+=prev; return p
fits=[sp.Turnbull.fit(x=x,c=c,n=n,tl=tl,tr=tr,turnbull_estimator="Kaplan-Meier"),sp.Turnbull.fit(x=np.vstack([x,[0,0]]),c=np.r_[c,1],n=np.r_[n,4],tl=np.r_[tl,-inf],tr=np.r_[tr,inf],turnbull_estimator="Kaplan-Meier")]
for t,m in zip(("without","with"),fits): p=of(m); print(t,"log-likelihood of D_0",ll(p),"x",m.x.tolist(),"R",np.round(m.R,4).tolist(),"mass",round(p.sum(),6))
best=-np.inf
for s in range(12):
    p=np.random.default_rng(s).dirichlet(np.ones(len(cells)))
    for _ in range(60000):
        a=A@p; v=V@p; g=(A.T@(n/a))*p+((1-V).T@(n/v))*p; q=g/g.sum()
        if np.abs(q-p).max()<1e-14: break
        p=q
    print("own EM from start",s,"steps",_,"ll",round(ll(p),8),"S(2.5)",round(sum(w for w,q in zip(p,cells) if q[1]>=2.5 or (q[0]=="in" and q[1]>=2)),4),end="; " if s%2==0 else "\n")
