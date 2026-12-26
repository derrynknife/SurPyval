"""Theorem 20: the code's B and its two answers against exact T (fractions, by vertices) and a search of my own."""
import sys,time,itertools,numpy as np,warnings,collections; warnings.simplefilter("ignore")
from fractions import Fraction as Fr
from scipy.optimize import minimize
from surpyval.utils.frailty_proof import Histories,Windows,Gamma,at_the_end,runs_to_the_end
part=int(sys.argv[1]); r=np.random.default_rng([8900,part]); C=collections.Counter(); t0=time.time(); worst=0; bad=[]
def exactT(v,X,E):
    """min over eta of sum (v+x eta)_+, v_e+x_e eta>=0 on E: at a vertex where p of the G numbers are 0 (p = rank)."""
    V=[Fr(float(a)) for a in v]; Q=[[Fr(float(b)) for b in x] for x in X]; p=len(Q[0]); best=None
    for idx in itertools.combinations(range(len(V)),p):
        A=[Q[i][:]+[-V[i]] for i in idx]; ok=True
        for c in range(p):
            k=next((i for i in range(c,p) if A[i][c]!=0),None)
            if k is None: ok=False;break
            A[c],A[k]=A[k],A[c]; A[c]=[z/A[c][c] for z in A[c]]
            for i in range(p):
                if i!=c: A[i]=[a-A[i][c]*b for a,b in zip(A[i],A[c])]
        if not ok: continue
        eta=[A[i][p] for i in range(p)]; s=[V[i]+sum(a*b for a,b in zip(Q[i],eta)) for i in range(len(V))]
        if any(s[i]<0 for i in E): continue
        t=sum(max(z,0) for z in s); best=t if best is None or t<best else best
    return best
def L(phi,th,w,n,of,G):
    b=phi[1]; m=np.delete(w.X,1,1)@np.r_[phi[0],phi[2:]]
    with np.errstate(all="ignore"):
        hi=m+b*w.high; lo=np.where(np.isfinite(w.low),b*(w.low-w.high),-np.inf)
        la=hi-np.log(b)+np.log(-np.expm1(lo)) if b>0 else hi+np.log(np.expm1(lo)/b)
    A=np.logaddexp.reduceat(la,np.flatnonzero(np.r_[True,of[1:]!=of[:-1]]))
    y=np.log(th)+A; vg=np.array([w.high[of==g].max() for g in range(G)]); xg=np.array([np.delete(w.X,1,1)[of==g][0] for g in range(G)])
    return float(np.sum(n*(xg@np.r_[phi[0],phi[2:]]+b*vg))-np.sum((n+1/th)*np.logaddexp(0,y)))
while time.time()-t0<75:
    G=int(r.integers(2,8)); p=int(r.integers(0,3)); per=r.integers(1,3,G); of=np.repeat(np.arange(G),per); power=r.random()<.6
    z=r.integers(0,3,(G,p))/2. if r.random()<.5 else np.round(r.normal(size=(G,p)),2); end=np.log(np.round(r.uniform(20,100,G),1)) if power else np.round(r.uniform(.3,1,G),2)
    high=np.repeat(end,per); 
    for g in range(G):
        if per[g]==2 and r.random()<.5: high[np.flatnonzero(of==g)[1]]-=.2
    low=np.full(high.size,-np.inf) if power else np.where(r.random(high.size)<.3,.1,0.)
    if power and r.random()<.4: low=np.where(r.random(low.size)<.4,high-1.,low); 
    if power and np.isfinite(low).all(): continue
    n=(r.random(G)<.7).astype(float); 
    if n.sum()<1: continue
    X=np.c_[np.ones(G),z]
    if np.linalg.matrix_rank(X)<1+p: continue
    w=Windows(low,high,np.insert(X,1,0.0,axis=1)[of],np.ones(of.size,int),of); S=np.r_[n.sum(),n@end,n@z]
    h=Histories(np.r_[S],n,w,None,True); 
    try: e=at_the_end(h)
    except Exception as q: C["raises "+type(q).__name__]+=1; bad.append(str(q)[:90]); continue
    T=exactT(end,X,np.flatnonzero(n>0))
    if e is None: C["T 0 (a direction)" if T is not None and T<1e-6 else "no answer though T>0"]+=1; continue
    C["T"]+=1; lo,hi=Fr(e.T),Fr(e.T)+Fr(e.room)
    if not lo<=T<=hi: C["T NOT between the two"]+=1; bad.append((float(T),float(lo),float(hi)))
    m=n.sum(); I=np.array([(high[of==g]==end[g]).sum() for g in range(G)]); B=-m*np.log(float(T)/m)-m-np.log(I[n>0]).sum()
    phi=np.zeros(2+p); phi[1]=1; phi[0]=np.log(S[0]/h.at(phi[None]).A.sum()); none=runs_to_the_end(Gamma(h),phi); C["none" if none else "not said to be none"]+=1
    top=-np.inf; f=lambda q:-L(np.r_[q[0],np.exp(q[1]),q[2:-1]],np.exp(q[-1]),w,n,of,G)
    for b0,t in ((1,-3),(3,0),(10,2),(100,5),(1000,7)):
        a=minimize(lambda q:min(f(q),1e9) if np.isfinite(f(q)) else 1e9,np.r_[-b0*end.mean(),np.log(b0),np.zeros(p),t],method="Nelder-Mead",options=dict(maxiter=2500,maxfev=2500,xatol=1e-7,fatol=1e-10)); top=max(top,-a.fun)
    if none and top>=B: C["NONE BUT A POINT REACHES B"]+=1; bad.append((top,B))
    if none: worst=max(worst,top-B)
    else: C["  there a point is above B" if top>B else "  there none found above B"]+=1
print(part,dict(C),"nearest to B where none: %.3g"%worst,bad[:3])
