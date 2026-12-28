"""The Uniform's likelihood written from the data, and the best ends by a grid through every cell and climbs within the cells."""
import numpy as np
from scipy.optimize import minimize
INF=np.inf
def rows(x=None,c=None,n=None,tl=None,tr=None,xl=None,xr=None):
    if x is not None: x=np.asarray(x,float); m=len(x); c=np.zeros(m,int) if c is None else np.asarray(c); lo=np.where(c==0,x,np.where(c==1,x,-INF)); hi=np.where(c==0,x,np.where(c==1,INF,x)); ex=c==0
    else: lo,hi=np.asarray(xl,float),np.asarray(xr,float); m=len(lo); ex=lo==hi
    t=np.full(m,-INF) if tl is None else np.broadcast_to(np.asarray(tl,float),m); r=np.full(m,INF) if tr is None else np.broadcast_to(np.asarray(tr,float),m)
    lo=np.where(ex,lo,np.maximum(lo,t)); hi=np.where(ex,hi,np.minimum(hi,r)); n=np.ones(m) if n is None else np.asarray(n,float)
    k=ex|(lo!=t)|(hi!=r)   # (a range that is all of its window says nothing)
    return tuple(v[k] for v in(lo,hi,t,r,n,ex))
def L(R,a,b):
    lo,hi,t,r,n,ex=R; a=np.asarray(a,float)[...,None]; b=np.asarray(b,float)[...,None]
    with np.errstate(all="ignore"):
        W=np.minimum(b,r)-np.maximum(a,t); S=np.minimum(b,hi)-np.maximum(a,lo); ok=np.where(ex,(lo>=a)&(lo<=b)&(W>0),(S>0)&(W>0))
        v=np.where(ex,-np.log(W),np.where(S==W,0.,np.log(S)-np.log(W)))*n
        return np.where(np.all(ok,-1),np.sum(np.where(ok,v,0),-1),-INF)
def best(R,starts=()):
    lo,hi,t,r,n,ex=R; al=np.min(np.where(ex,lo,hi)); be=np.max(np.where(ex,hi,lo)); P=np.unique(np.concatenate([lo,hi,t,r])); P=P[np.isfinite(P)]
    if not (np.isfinite(al) and np.isfinite(be)): raise ValueError('only running or only found')
    d=max(P[-1]-P[0],1e-300)
    def pts(B,top):
        # B breakpoints increasing on the way out from the edge at 0
        B=np.unique(np.r_[0.,B[B>0]]); out=[B]
        for u,v in zip(B[:-1],B[1:]): out.append(u+(v-u)*np.r_[1e-9,1e-4,.01,.05,.12,.25,.4,.5,.6,.75,.88,.95,.99])
        out.append(B[-1]+d*2.**np.arange(-12,40)); out.append(d*2.**np.arange(-34.,0)); return np.unique(np.concatenate(out))
    A=al-pts(al-P,0); Bb=be+pts(P-be,0)
    X,Y=np.meshgrid(A,Bb,indexing="ij"); V=np.concatenate([L(R,X[i:i+20],Y[i:i+20]) for i in range(0,len(A),20)])
    pad=np.pad(V,1,constant_values=-INF); loc=np.isfinite(V)
    for i in(-1,0,1):
        for j in(-1,0,1): loc&=V>=pad[1+i:1+i+len(A),1+j:1+j+len(Bb)]
    I=np.argwhere(loc); I=I[np.argsort(-V[loc])][:12]; S=[(A[i],Bb[j]) for i,j in I]+[tuple(s) for s in starts]; out=[]
    for a,b in S:
        v=float(L(R,a,b))
        for _ in range(40):
            v0=v
            for side in (0,1):
                # golden search in the pieces about the point, each end in turn
                c=np.unique(np.r_[P,al,be]); y=(a,b)[side]; cut=c[c<=al] if side==0 else c[c>=be]
                k=np.r_[cut[cut<y][-1:],cut[cut>y][:1]] if len(cut) else np.zeros(0); 
                l=k[0] if len(k) and k[0]<y else y-(d+abs(b-a)) if side==0 else be; u=k[-1] if len(k) and k[-1]>y else (al if side==0 else y+(d+abs(b-a)))
                for p,q in ((l,y),(y,u)):
                    if q<=p: continue
                    for _ in range(9):
                        g=np.linspace(p,q,41); w=L(R,g,np.full(41,b)) if side==0 else L(R,np.full(41,a),g); m=int(np.argmax(w))
                        if w[m]>v: v=float(w[m]); a,b=(g[m],b) if side==0 else (a,g[m])
                        p,q=g[max(m-1,0)],g[min(m+1,40)]
            z=minimize(lambda s:-float(L(R,min(s[0],al),max(s[1],be))) if np.isfinite(L(R,min(s[0],al),max(s[1],be))) else 1e300,[a,b],method="Nelder-Mead",options=dict(initial_simplex=[[a,b],[a-1e-3*(b-a),b],[a,b+1e-3*(b-a)]],maxiter=200,xatol=1e-12*(b-a),fatol=1e-14))
            if -z.fun>v: a,b,v=min(z.x[0],al),max(z.x[1],be),-z.fun
            if v-v0<1e-11*(1+abs(v)): break
        out.append((v,a,b))
    out.sort(key=lambda q:-q[0]); return out,(al,be,P[0],P[-1])
