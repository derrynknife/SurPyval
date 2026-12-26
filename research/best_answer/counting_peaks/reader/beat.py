"""Points that ceiling.py proves the best Weibull, against a search of its own by the likelihood written apart (chances, not hazards). Seeds 81000 + s."""
import sys,numpy as np; from scipy.optimize import minimize; from ceiling import Rows
np.seterr(all="ignore"); from math import inf
def ll(P,A,E,L,R,n):
    b=np.exp(P[:,1:2]); H=lambda t: np.where(t==inf,np.inf,np.exp(b*(np.log(np.where(t==inf,1,np.maximum(t,1e-300)))-P[:,:1])))*(t>0)
    ex=A==E; h=lambda p,q: np.where(np.isinf(H(q)),0,np.log(-np.expm1(-(H(q)-H(p)))))
    num=-H(A)+np.where(ex,P[:,1:2]+b*(np.log(np.where(A>0,A,1))-P[:,:1]),h(A,E)); den=-H(L)+h(L,R); v=(n*(num-den)).sum(1); return np.where(np.isfinite(v),v,-1e12)
def sample(s):
    r=np.random.default_rng(81000+s); m=int(r.integers(2,10)); W=[]
    while len(W)<m:
        k=r.integers(0,4); u=float(r.integers(1,30))*(.1 if s%4==3 else 1); v=u+float(r.integers(1,20)); l=float(r.choice([0,0,1,3,8])); q=float(r.choice([inf,inf,20,40,60]))
        a,e={0:(u,u),1:(u,q),2:(l,u),3:(u,v)}[int(k)]
        if (l<u<=q if k in(0,2) else l<=u<q if k==1 else l<=u and v<=q): W.append((a,e,l,q,int(r.integers(1,9))))
    return [np.array(x,float) for x in zip(*W)]
C={}
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    A,E,L,R,n=sample(s); k=~((A==L)&(E==R))
    if not k.any(): continue
    A,E,L,R,n=[x[k] for x in (A,E,L,R,n)]; rows=Rows(A,E,L,R,n); b,phi,val,h=rows.best_found(); ok,pc,rd,why=rows.prove(value=val); low=rows.prove(value=val-1e-3)[0]
    c=(n[(A==E)]).sum()*0; T=np.concatenate([A,E,L,R]); T=np.log(T[(T>0)&np.isfinite(T)]); g=np.stack(np.meshgrid(np.linspace(T.min()-3,T.max()+6,160),np.linspace(-6,6,160)),-1).reshape(-1,2)
    v=ll(g,A,E,L,R,n); top=-1e99
    for i in np.argsort(-v)[:3].tolist()+[int(np.argmax(np.where(np.abs(g[:,1]-z)<.7,v,-1e13))) for z in (-3,-1,0,1,2.5)]:
        o=minimize(lambda p:-ll(p[None],A,E,L,R,n)[0],g[i],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=3000)); top=max(top,-o.fun)
    st="PROVEN" if ok else "no"; C[st,low]=C.get((st,low),0)+1
    if ok and (top>val+1e-6 or top<val-1e-6) or low and ok: print("CHECK",s,val,top,b,pc,"low proven",low,flush=True)
    if not ok and s%1==0: print("not",s,round(val,5),round(top,5),"shape",round(b,4),why,flush=True)
print(C)
