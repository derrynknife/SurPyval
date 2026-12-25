"""Step 3: every window finite. Cover the plane (s, t=-1/(2 sigma^2)) with triangles; bound L on each; stop when every bound is <= B+tol
("not above B": by more than tol, which is less than "none"), or some point beats B by more than tol ("maximum"). log-integral over a range is convex in (s,t): it lies under its chord and over its tangent."""
from nb import *
GX,GW=np.polynomial.legendre.leggauss(64)
def K(l,r,T,grad=False):  # T (...,2) -> log integral (and its gradient) of exp(s x + t x^2) over (l,r), scaled axis; an end may be infinite
    s_,t=T[...,0,None],T[...,1,None]; bad=((r==inf)&((t>=0)&(s_>=0)))|((l==-inf)&((t>=0)&(s_<=0)))
    p=np.clip(np.where(t<0,-s_/(2*np.where(t<0,t,-1)),np.where(s_>=0,inf,-inf)),l,r); p=np.where(np.isfinite(p),p,0.)   # the peak
    g=np.abs(s_+2*t*p); g=np.where((p>l)&(p<r),0.,g); w=80/(g+np.sqrt(g*g+160*np.abs(t))+1e-300)                         # 40 nats down
    u,v=np.maximum(l,p-w),np.minimum(r,p+w); x=((u+v)/2)[...,None]+((v-u)/2)[...,None]*GX; d=x-p[...,None]
    e=d*(s_+2*t*p)[...,None]+t[...,None]*d*d; q=np.exp(e)*GW; S=q.sum(-1)
    k=np.where(bad,inf,np.log(S*(v-u)/2)+s_*p+t*p*p)
    if not grad: return k
    q=q/S[...,None]; return k,np.stack([(q*x).sum(-1),(q*x*x).sum(-1)],-1)
def over(q):  # the most that a concave function can be between neighbouring points, from its values q at even steps: it is under the line through the two points before, and under the one through the two after
    with np.errstate(all="ignore"):
        a,b=q[:-1],q[1:]; L=np.full(len(a),inf); R=L.copy()
        L[1:]=np.where(np.isfinite(a[1:])&np.isfinite(a[:-1]),np.maximum(a[1:],2*a[1:]-a[:-1]),inf)
        R[:-1]=np.where(np.isfinite(b[:-1])&np.isfinite(b[1:]),np.maximum(b[:-1],2*b[:-1]-b[1:]),inf)
    m=np.minimum(L,R); return np.where((a==-inf)&(b==-inf),-inf,m)
def settle(rows,B,tol=1e-6,cap=400000,t_max=20):
    import time; t0=time.time()
    fi=[q for r in rows for q in r if abs(q)<inf]; lo=min(fi); hi=max(fi); c=(lo+hi)/2; h=(hi-lo)/2; z=lambda q:(np.array(q,float)-c)/h
    l,r,tl,tr=(z([q[i] for q in rows]) for i in range(4)); ex=l==r; nx=int(ex.sum()); B=B+nx*np.log(h)   # density on the scaled axis
    X=np.array([l[ex].sum(),(l[ex]**2).sum()])
    if len(set(l[ex]))<2: return "no answer (fewer than two exact ages)",0
    def C(T): return T@X-K(tl[ex],tr[ex],T).sum(-1)               # exact rows alone: one hill, and L <= C
    def LL(T): return T@X+K(l[~ex],r[~ex],T).sum(-1)-K(tl,tr,T).sum(-1)
    cu=np.flatnonzero(~ex)
    def fg(q):
        T=np.array([q[0],-np.exp(q[1])]); k,d=K(tl[ex],tr[ex],T,True); g=X-d.sum(0); return -(T@X-k.sum()),-np.array([g[0],g[1]*T[1]])
    o=min((minimize(fg,[0.,y],jac=True,method="L-BFGS-B",bounds=[(None,None),(-25,25)]) for y in (-.7,2.,-4.)),key=lambda o:o.fun)
    top=np.array([o.x[0],-np.exp(o.x[1])]); low=min(B,-o.fun)
    # C is one hill. If C is lower all along the box's edge than at `top` inside it, it is lower still outside: a line from `top` to a
    # point outside crosses the edge. So outside the box L <= C <= max on the edge < B, whether or not `top` is the exact summit.
    a=np.array([1.,1.,1.])
    for _ in range(80):
        s0,s1,t0_=top[0]-a[0],top[0]+a[1],top[1]-a[2]; g=np.linspace(0,1,400)[:,None]
        e=[C(np.hstack([0*g+s0,t0_*g])),C(np.hstack([0*g+s1,t0_*g])),C(np.hstack([s0+(s1-s0)*g,0*g+t0_]))]
        w=[over(q).max()>low-.05 for q in e]                  # (every point of the edge, not only the 400)
        if not any(w): break
        a=np.where(w,a*1.6,a)
    else: return "no answer (box)",0
    V=np.array([[[s0,0],[s1,0],[s0,t0_]],[[s1,0],[s1,t0_],[s0,t0_]]]); seen=0
    while len(V):
        if seen>cap or time.time()-t0>t_max: return "no answer (time)",seen
        nxt=[]
        for v in np.array_split(V,max(1,len(V)*len(rows)//40000+1)):
            m=v.mean(1); kw,dw=K(tl,tr,m,True)                     # tangent of the windows at the centre
            dv=v-m[:,None]; up=v@X-kw[:,ex].sum(-1)[:,None]-np.einsum("ijd,id->ij",dv,dw[:,ex].sum(1)) if nx else 0
            if len(cu):                                            # chord of the range at the corners, less the window's tangent; or 0, as P <= 1
                kr=K(l[cu],r[cu],v); y=kr-kw[:,None,cu]-np.einsum("ijd,ind->ijn",dv,dw[:,cu]); y=np.where((~np.isfinite(y)).any(1)[:,None]|(y.min(1)>0)[:,None],0.,y); up=up+y.sum(-1)
            if (LL(m)>B+tol).any(): return "maximum",seen
            b=v[up.max(1)>B+tol]; nxt.append(b)
        seen+=len(V); V=np.concatenate(nxt)
        if len(V):   # split the longest side, measured in what the windows' spread makes of it
            m=V.mean(1); x=np.linspace(-1,1,33); F=np.stack([x,x*x],-1); e=np.exp((m@F.T)-(m@F.T).max(1,keepdims=True)); e/=e.sum(1,keepdims=True)
            mu=e@F; cov=np.einsum("ig,gd,gk->idk",e,F,F)-mu[:,:,None]*mu[:,None,:]+1e-9*np.eye(2)
            q=np.stack([V[:,1]-V[:,0],V[:,2]-V[:,1],V[:,0]-V[:,2]],1); i=np.einsum("ijd,idk,ijk->ij",q,cov,q).argmax(1); n=np.arange(len(V))
            A,Bv,D=V[n,i],V[n,(i+1)%3],V[n,(i+2)%3]; M=(A+Bv)/2
            V=np.concatenate([np.stack([A,M,D],1),np.stack([M,Bv,D],1)])
    return "not above B",seen                                  # by more than tol. (That nothing reaches B needs the slope at the limit law as well.)
