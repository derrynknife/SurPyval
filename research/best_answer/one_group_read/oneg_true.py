"""Two groups, windows that close: is there a best answer? By a curve of my own."""
import numpy as np
from scipy.optimize import minimize_scalar as ms
def l1me(d): 
    with np.errstate(all="ignore"): return np.where(d<.7,np.log(-np.expm1(-d)),np.log1p(-np.exp(-d)))
def rows(d,b,g):
    k=d["Z"][:,0]==g; X,c,n,tl,tr=d["X"][k],d["c"][k],d["n"][k],np.maximum(d["tl"][k],0),d["tr"][k]
    u=max(d["X"].max(),np.max(np.where(np.isfinite(d["tr"]),d["tr"],0)))
    p=lambda v:(v/u)**b
    a=np.where(c==-1,tl,X[:,0]); e=np.where(c==1,tr,X[:,1])
    return c,n,p(a),p(e),p(tl),p(tr),np.log(b)-np.log(X[:,0])+b*np.log(X[:,0]/u)
def best(d,b,g):
    c,n,A,E,L,T,ld=rows(d,b,g)
    shut=np.isfinite(T); fail=c==0
    rng=~fail; opn=rng&np.isinf(E)
    fin=np.where(fail|(rng&~opn),1,0)
    lim=None
    if np.all(fin==shut):
        num=np.where(fail,ld,np.where(opn,0,np.log(np.where(opn,1,E-A)))); den=np.where(shut,np.log(np.where(shut,T-L,1)),0)
        mid=np.where(fail,A,np.where(opn,A,(A+np.where(opn,0,E))/2)); md=np.where(shut,(np.where(shut,T,0)+L)/2,L)
        slope=float(np.sum(n*(md-mid)))
        if slope<=0: return float(np.sum(n*(num-den))),True,slope
    def f(s):
        k=np.exp(np.atleast_1d(s))[:,None]
        num=np.where(fail,s_(s)+ld-k*A,-k*A+np.where(opn,0,l1me(k*np.where(opn,1,E-A))))
        den=-k*L+np.where(shut,l1me(k*np.where(shut,T-L,1)),0)
        return np.sum(n*(num-den),axis=1)
    s_=lambda s:np.atleast_1d(s)[:,None]
    G=np.linspace(-45,45+0*b,361)
    m=np.min(np.where(A>0,A,np.inf)); G=np.linspace(-40,max(10,-np.log(m)+10) if np.isfinite(m) else 40,500)
    with np.errstate(all="ignore"): v=f(G)
    v=np.where(np.isfinite(v),v,-np.inf); i=int(np.argmax(v))
    r=ms(lambda s:-float(f(s)[0]),bounds=(G[max(i-1,0)],G[min(i+1,len(G)-1)]),method="bounded",options=dict(xatol=1e-10))
    return max(-r.fun,v[i]),i in(0,),None
def curve(d,b):
    q=[best(d,b,g) for g in (0.,1.)]
    return q[0][0]+q[1][0],[x[1] for x in q]
def truth(d,far=3):
    B=np.exp(np.linspace(np.log(.003),np.log(3000),300)); v=[]
    with np.errstate(all="ignore"):
        v=np.array([curve(d,b)[0] for b in B]); v=np.where(np.isfinite(v),v,-np.inf); i=int(np.argmax(v))
        if i in(0,len(B)-1): return v[i],B[i],"end",v
        r=ms(lambda t:-curve(d,np.exp(t))[0],bounds=np.log([B[i-1],B[i+1]]),method="bounded",options=dict(xatol=1e-10))
        b=float(np.exp(r.x)); w=curve(d,b)
    return w[0],b,w[1],v
