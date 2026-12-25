"""A ceiling on a truncated log-likelihood over the whole half-plane of
(a, b), z = a*y + b, for the four laws with a log-concave density behind seven
families. notes.md has the argument for each function here, by its name.

y is scaled so that every finite age lies in [0, 1]. The regions:

  main   a0<=a<=A, -Z-a<=b<=Z   triangles              ceilings, solve
  steep  a>=A                   lemmas 1 and 2, sweep  steep, sweep
  strip  a<=a0, -Z-a0<=b<=Z     slope bounds           by_slope, strip
  tails  b>=Z or a+b<=-Z, a<=A  slope bounds           by_slope, tail

Ordinary floating point: see "What this is not" in notes.md."""
import numpy as np, time
from scipy.special import log_ndtr, log_expit
inf=np.inf
GX,GW=np.polynomial.legendre.leggauss(8); GX=GX/2; GW=GW/2
def l1m(v):  # log(1-exp(v)), v<=0
    return np.where(v>-.693,np.log(-np.expm1(np.minimum(v,-1e-300))),np.log1p(-np.exp(np.minimum(v,-1e-300))))
class Fam:
    def __init__(s,name):
        s.name=name
        s.lg,s.lG,s.lS,s.rho,s.lamS,s.lamG,s.K,s.gm={
        "normal":(lambda z:-.5*z*z-.9189385332046727,log_ndtr,lambda z:log_ndtr(-z),lambda z:-z,.79788,.79788,np.exp(.5),.398943),
        "logistic":(lambda z:log_expit(z)+log_expit(-z),log_expit,lambda z:log_expit(-z),lambda z:-np.tanh(z/2),.5,.5,1.27155,.25),
        "smallest":(lambda z:z-np.exp(np.minimum(z,700)),lambda z:np.where(z<-37,z,l1m(-np.exp(np.clip(z,-700,700)))),lambda z:-np.exp(np.minimum(z,700)),lambda z:1-np.exp(np.minimum(z,700)),1.,.58197,2.0511,.367880),
        "largest":(lambda z:-z-np.exp(np.minimum(-z,700)),lambda z:-np.exp(np.minimum(-z,700)),lambda z:np.where(z>37,-z,l1m(-np.exp(np.clip(-z,-700,700)))),lambda z:-1+np.exp(np.minimum(-z,700)),.58197,1.,2.0511,.367880)}[name]
    def rel(s,m,d):  # log g(m+d) - log g(m)
        if s.name=="normal": return -d*(m+d/2)
        if s.name=="smallest": return d-np.exp(np.minimum(m,700))*np.expm1(d)
        if s.name=="largest": return -d-np.exp(np.minimum(-m,700))*np.expm1(-d)
        return s.lg(m+d)-s.lg(m)
    def lhS(s,z):  # log g/S
        return z if s.name=="smallest" else s.lg(z)-s.lS(z)
    def lhG(s,z):  # log g/G
        return -z if s.name=="largest" else s.lg(z)-s.lG(z)
    def mass(s,u,v,w,grad=False):
        """log(G(v)-G(u)) and its derivatives in u and v."""
        with np.errstate(all="ignore"):
            iu,iv=np.isneginf(u),np.isposinf(v); U=np.where(iu,-1e300,u); V=np.where(iv,1e300,v)
            U0,V0=np.where(iu,0,u),np.where(iv,0,v)
            Gu,Gv=np.where(iu,-inf,s.lG(U0)),np.where(iv,0.,s.lG(V0)); Su,Sv=np.where(iu,0.,s.lS(U0)),np.where(iv,-inf,s.lS(V0))
            up=Su+l1m(Sv-Su); lo=Gv+l1m(Gu-Gv); up=np.where(iv,Su,up); lo=np.where(iu,Gv,lo)
            out=np.where(Gu>Su,up,lo); out=np.where(iu&iv,0.,out)
            # a narrow stretch keeps no digits of the difference: midpoint density
            mid=U0+w/2; near=(w*(1+np.abs(s.rho(mid)))<.5)&~iu&~iv
            if near.any():
                j=np.nonzero(near); wm,mm=np.broadcast_to(w,near.shape)[j],mid[j]
                out[j]=s.lg(mm)+np.log(wm)+np.log((GW*np.exp(s.rel(mm[:,None],wm[:,None]*GX))).sum(-1))
            if not grad: return out
            top=Gu>Su; e1=l1m(np.where(top,Sv-Su,Gu-Gv)); e1=np.where(np.where(top,iv,iu),0.,e1)
            lu=np.where(top,s.lhS(U0),s.lhG(U0)+(Gu-Gv))-e1; lv=np.where(top,s.lhS(V0)+(Sv-Su),s.lhG(V0))-e1
            if near.any():
                k=out[j]-s.lg(mm); lu[j]=s.rel(mm,-wm/2)-k; lv[j]=s.rel(mm,wm/2)-k
            du=np.where(iu,0.,-np.exp(lu)); dv=np.where(iv,0.,np.exp(lv))
        return out,du,dv
MIRROR={"normal":"normal","logistic":"logistic","smallest":"largest","largest":"smallest"}
class Prob:
    def __init__(s,law,p,q,l,r,n,ex):
        fin=np.concatenate([v[np.isfinite(v)] for v in(p,q,l,r)]); s.y0,s.w=fin.min(),np.ptp(fin)
        s.p,s.q,s.l,s.r=((v-s.y0)/s.w for v in(p,q,l,r)); s.n,s.ex=n,ex; s.F=Fam(law); s.law=law
        s.dens=-(n*ex).sum()*np.log(s.w)
    def mirrored(s):
        o=object.__new__(Prob); o.p,o.q,o.l,o.r=1-s.q,1-s.p,1-s.r,1-s.l; o.n,o.ex,o.law=s.n,s.ex,MIRROR[s.law]; o.F=Fam(o.law); o.dens=s.dens; return o
    def parts(s,a,b,grad=False):
        """C1 (row) and C2 (window), one value a row; with grad, C1's in a and b."""
        a,b=a[...,None],b[...,None]; F=s.F
        z=lambda v:np.where(np.isinf(v),v,a*np.where(np.isinf(v),0,v)+b)
        zp,zq=z(s.p),z(s.q); lx=np.log(a)+F.lg(np.where(np.isinf(zp),0,zp))
        c2=F.mass(z(s.l),z(s.r),a*(s.r-s.l)); wr=a*np.where(s.ex,1.,s.q-s.p)
        if not grad: return np.where(s.ex,lx,F.mass(zp,zq,wr)),c2
        m,du,dv=F.mass(zp,zq,wr,True); rz=F.rho(np.where(np.isinf(zp),0,zp))
        P,Q=np.where(np.isinf(s.p),0,s.p),np.where(np.isinf(s.q),0,s.q)
        ga=np.where(s.ex,1/a+rz*P,du*P+dv*Q); gb=np.where(s.ex,rz,du+dv)
        return np.where(s.ex,lx,m),c2,ga,gb
    def L(s,a,b):
        with np.errstate(all="ignore"):
            c1,c2=s.parts(np.asarray(a,float),np.asarray(b,float)); v=((c1-c2)*s.n).sum(-1)
        return np.where(np.isfinite(v),v,-inf)
# ---- slope bounds: a row's best share of its window, with the slope of the log density in [lo(T), hi(T)] ----
def area(s,d,up=False):
    """int_0^d exp(s t) dt. Past exp's range a lower bound of it, or inf with up."""
    with np.errstate(all="ignore"):
        x=s*d; v=np.where(x==0,d,np.where(np.isinf(d),np.where(s<0,-1/s,inf),np.expm1(np.minimum(x,700))/np.where(s==0,1,s)))
        return np.where(x>700,inf,v) if up else v
REACH=(0.,1.,3.,10.,40.,200.,1000.)
def by_slope(P,lo,hi):
    """Upper bound of log(row/window). hi(T): most the slope is from y=-T on; lo(T): least it is up to y=1+T. Arrays of cells."""
    p,q,l,r=(v[None,:] for v in(P.p,P.q,P.l,P.r)); H,Lo=hi(0.)[:,None],lo(0.)[:,None]
    best=0
    with np.errstate(all="ignore"):
        # to the left of p (or x): exp(psi(y)-psi(p)) >= exp(hi*(y-p)) for y<p
        left=0
        for T in REACH:
            d=np.where(np.isinf(l),p+T,p-l); h=np.where(np.isinf(l),hi(T)[:,None],H); left=np.maximum(left,np.where(np.isinf(p),0,area(-h,d)))
        right=0
        for T in REACH:
            d=np.where(np.isinf(r),1+T-q,r-q); o=np.where(np.isinf(r),lo(T)[:,None],Lo); right=np.maximum(right,np.where(np.isinf(q),0,area(o,d)))
        ex=-np.log(left+right)
        # row itself, against each side: at most, from p: exp(hi*(y-p)); from q: exp(-lo*(q-y))
        w=q-p
        rowp=np.where(np.isinf(q),np.where(H<0,-1/H,inf),area(H,w,True)); rowq=np.where(np.isinf(p),np.where(Lo>0,1/Lo,inf),area(-Lo,w,True))
        R=np.where(left>0,left/rowp,0)+np.where(right>0,right/rowq,0); R=np.where(np.isnan(R),0,R)
        out=np.where(P.ex,ex,-np.log1p(R))
    return np.where(np.isnan(out),inf,out)
def tail(P,Z,A,H,cells,e=None):
    """b>=Z, a<=A: upper bounds over cells of h=-slope at y=0, the last one open."""
    F=P.F
    if e is None: e=np.concatenate([[0],np.geomspace(H*1e-5,H,cells),[inf]]); h1,h2=e[:-1],e[1:]
    else: h1,h2=e
    amax=np.minimum(A,h2/abs(float(F.rho(np.array(Z)))))
    def lo(T):
        y=1+T
        with np.errstate(all="ignore"):
            if P.law=="normal": v=-h2-amax**2*y
            elif P.law in("logistic",): v=-amax
            elif P.law=="largest": v=-amax
            else: v=-(h2+amax)*np.exp(np.minimum(amax*y,700))+amax
        return np.where(np.isinf(h2),-1e300,v)
    def hi(T): # before y=0 the slope is higher: only used with l=-inf, where the masses are bounded below
        return -h1 if T==0 else np.full(len(h1),inf)
    u=by_slope(P,lo,hi)
    with np.errstate(all="ignore"):
        noL=np.isinf(P.l); S,G=float(F.lS(np.array(Z))),float(F.lG(np.array(Z)))
        alt=np.where(P.ex,np.log(amax)[:,None]+float(F.lg(np.array(Z)))-G,np.where(np.isinf(P.p),0.,S-G))
        u=np.where(noL,np.minimum(np.where(np.isnan(u),inf,u),alt),u)
    return (P.n*u).sum(1),e
def sweep(P,A,A2,m1,m2):
    """A<=a<=A2 with the mode's place in [m1,m2]: a row beyond the mode has a share of the stretch from the mode (or its window's
    start) on that falls with a and with the mode's distance, so its value at A and the near end of the cell bounds it."""
    F=P.F; m1,m2=m1[:,None],m2[:,None]
    with np.errstate(all="ignore"):
        z=lambda y,m:np.where(np.isinf(y),y,A*(np.where(np.isinf(y),0,y)-m))
        def side(l,p,q,m,flip):
            cut=np.maximum(l,m); u,v,w=z(cut,m),z(p,m),z(q,m)
            G=Fam(MIRROR[P.law]) if flip else F; dens=np.log(A)+G.lg(v)-G.mass(u,v,A*(p-cut)); non=G.mass(v,w,A*(q-p))-G.mass(u,w,A*(q-cut))
            return np.where((p>m)&(p>l),np.where(P.ex,dens,non),inf)
        up=side(np.broadcast_to(P.l,(len(m1),len(P.n))),np.broadcast_to(np.where(np.isinf(P.p),-1e300,P.p),(len(m1),len(P.n))),np.broadcast_to(P.q,(len(m1),len(P.n))),m2,False)
        dn=side(np.broadcast_to(-P.r,(len(m1),len(P.n))),np.broadcast_to(np.where(np.isinf(P.q),-1e300,-P.q),(len(m1),len(P.n))),np.broadcast_to(-P.p,(len(m1),len(P.n))),-m1,True)
        d0=np.where(P.ex,np.minimum(P.p-P.l,P.r-P.q),1.); near=np.where(P.ex,np.log(F.K)+np.log(np.maximum(A2,1/d0)),0.)
        u=np.minimum(np.minimum(np.where(np.isnan(up),inf,up),np.where(np.isnan(dn),inf,dn)),near)
    return (P.n*u).sum(1)
def refine(f,x1,x2,thr,most=60000,rounds=26):
    """The highest ceiling over cells [x1,x2] of f, with the cells above thr halved; stops early where that does not help."""
    top=-inf; n=0
    for _ in range(rounds):
        u=f(x1,x2); u=np.where(np.isnan(u),inf,u); n+=len(u); k=u>=thr
        if (~k).any(): top=max(top,u[~k].max())
        if not k.any(): return top,n
        if n>most or np.isinf(x2[k]).any(): return u[k].max(),n
        x1,x2=x1[k],x2[k]; m=(x1+x2)/2; x1,x2=np.concatenate([x1,m]),np.concatenate([m,x2])
    return u.max(),n
def strip(P,Z,a0,cells,e=None):
    """0<a<=a0, -Z-a0<=b<=Z."""
    F=P.F
    if e is None: e=np.linspace(-Z-a0,Z,cells+1); b1,b2=e[:-1],e[1:]
    else: b1,b2=e
    lo=lambda T:np.minimum(0,a0*F.rho(b2+a0*(1+T))); hi=lambda T:np.maximum(0,a0*F.rho(b1-a0*T))
    u=by_slope(P,lo,hi)
    with np.errstate(all="ignore"):
        G1,G2,S1,S2=F.lG(b1)[:,None],F.lG(b2+a0)[:,None],F.lS(b1)[:,None],F.lS(b2+a0)[:,None]  # G1<=G<=G2, S2<=S<=S1
        noL,noR=np.isinf(P.l),np.isinf(P.r); w=np.where(P.ex,1.,np.minimum(P.q,1e9)-np.maximum(P.p,-1e9)); small=np.log(a0*w*F.gm)
        both=noL&noR
        alt=np.where(both,np.where(np.isinf(P.p),G2,np.where(np.isinf(P.q),S1,small)),np.where(noL,np.where(np.isinf(P.p),0.,small-G1),np.where(noR,np.where(np.isinf(P.q),0.,small-S2),inf)))
        u=np.minimum(u,alt)
    return (P.n*u).sum(1)
def steep(P,A,cells=600):
    """a>=A: lemmas 1 and 2, over cells of the mode's place."""
    F=P.F; e=np.unique(np.concatenate([[-inf,inf],np.linspace(0,1,cells),*[v[np.isfinite(v)] for v in(P.p,P.q)]])); m1,m2=e[:-1][:,None],e[1:][:,None]
    with np.errstate(all="ignore"):
        up=np.where(np.isfinite(P.p)&(P.p>P.l),np.minimum(P.p-m2,P.p-P.l),0); up=np.maximum(np.nan_to_num(up,posinf=1e9,neginf=0),0)
        dn=np.where(np.isfinite(P.q)&(P.q<P.r),np.minimum(m1-P.q,P.r-P.q),0); dn=np.maximum(np.nan_to_num(dn,posinf=1e9,neginf=0),0)
        loss=np.maximum(F.lamS*up,F.lamG*dn); half=np.where(P.ex,.5,1.)
        d0=np.minimum(P.p-P.l,P.r-P.q); d1=np.where(up>0,np.minimum(up/2,P.r-P.q),np.where(dn>0,np.minimum(dn/2,P.p-P.l),d0))
        gain=np.where(P.ex,np.log(F.K)+np.log(np.maximum(A,1/np.where(P.ex,np.where(loss>0,d1,d0),1))),0)
        # lemma 1 holds as well wherever the mode is
        g0=np.where(P.ex,np.log(F.K)+np.log(np.maximum(A,1/np.where(P.ex,d0,1))),0); row=np.minimum(gain-A*loss*half,g0); lossy=np.where(gain-A*loss*half<=g0,loss*half,0)
    D=(P.n*P.ex).sum(); E=(P.n*lossy).sum(1); U=(P.n*row).sum(1)
    return np.where(A*E>=D,U,inf)
EPS=2e-15
def ceilings(P,t):
    a,b=t[...,0],t[...,1]; ca,cb=a.mean(1),b.mean(1); n=P.n
    with np.errstate(all="ignore"):
        c1,c2c,ga,gb=P.parts(ca,cb,True); _,c2=P.parts(a,b)
        Lc=((c1-c2c)*n).sum(-1); Lc=np.where(np.isfinite(Lc),Lc,-inf)
        ta=ga[:,None,:]*(a-ca[:,None])[...,None]; tb=gb[:,None,:]*(b-cb[:,None])[...,None]
        pl=c1[:,None,:]+ta+tb-c2+EPS*(np.abs(c1[:,None,:])+np.abs(ta)+np.abs(tb)+np.abs(c2))
        zero=(~P.ex)&~(pl.mean(1)<=0); pl=np.where(zero[:,None,:],0.,pl); U=(pl*n).sum(-1).max(1); U=np.where(np.isnan(U),inf,U)
    return U,Lc,ca,cb
def solve(P,best,tol=1e-6,budget=200_000,Zs=None,trace=False):
    """(status, best, at, triangles, seconds, detail)."""
    t0=time.perf_counter(); thr=best+tol; info={}
    # steep
    A=4.
    while True:
        if steep(P,A).max()<thr: break
        A*=2
        if A>1e9: return "steep",best,None,0,time.perf_counter()-t0,info
    M=P.mirrored(); done=False; e=np.unique(np.concatenate([[-1e6,1e6],np.linspace(0,1,41),*[v[np.isfinite(v)] for v in(P.p,P.q)]])); nc=0
    while A>16:  # from the lemmas' A down, an octave at a time
        u,n=refine(lambda x,y:sweep(P,A/2,A,x,y),e[:-1],e[1:],thr,1500); nc+=n
        if not u<thr: break
        A/=2
    info["cells"]=nc
    for Z,a0 in (Zs or ([(6,.1),(10,.03),(20,3e-3),(60,1e-3),(200,3e-4),(1000,1e-4)] if P.law=="normal" else [(5,.1),(8,.03),(12,.01),(17,3e-3),(24,1e-3)] if P.law=="logistic" else [(4,1e-2),(5,1e-3),(7,1e-4),(9,1e-5),(12,3e-7),(16,1e-8)])):
        def tl(Q):
            h=16.
            for _ in range(14):
                if tail(Q,Z,A,h,0,(np.array([h]),np.array([inf])))[0][0]<thr: break
                h*=2
            else: return inf,0
            e=np.concatenate([[0],np.geomspace(h*1e-4,h,60)]); return refine(lambda x,y:tail(Q,Z,A,h,0,(x,y))[0],e[:-1],e[1:],thr,8000)
        e=np.linspace(-Z-a0,Z,61); us,n1=refine(lambda x,y:strip(P,Z,a0,0,(x,y)),e[:-1],e[1:],thr,8000)
        ut=um=inf; n2=n3=0
        if us<thr: ut,n2=tl(P)
        if us<thr and ut<thr: um,n3=tl(M)
        info["cells"]=info.get("cells",0)+n1+n2+n3
        if max(us,ut,um)<thr: done=True; break
    info.update(A=A,Z=Z,a0=a0,strip=us-best,up=ut-best,down=um-best,far=time.perf_counter()-t0)
    if not done: return "far",best,None,0,time.perf_counter()-t0,info
    # main: a in [a0,A], -Z-a<=b<=Z ; coordinates u=z(0)=b, v=z(1)=a+b
    ag=np.geomspace(a0,A,int(np.ceil(np.log(A/a0)/np.log(2)))+1); T=[]
    for a1,a2 in zip(ag[:-1],ag[1:]):
        k=max(2,int(np.ceil((2*Z+a2)/max(2.,a2))));
        lo1,hi1,lo2,hi2=-Z-a1,Z,-Z-a2,Z; f=np.linspace(0,1,k+1)
        B1,B2=lo1+(hi1-lo1)*f,lo2+(hi2-lo2)*f
        for i in range(k):
            T.append([(a1,B1[i]),(a1,B1[i+1]),(a2,B2[i])]); T.append([(a1,B1[i+1]),(a2,B2[i]),(a2,B2[i+1])])
    T=np.array(T); count=0; at=None; n=P.n
    while len(T):
        count+=len(T)
        if count>budget: return "budget",best,at,count,time.perf_counter()-t0,info
        keep=[]
        for i in range(0,len(T),20000):
            t=T[i:i+20000]; U,Lc,ca,cb=ceilings(P,t)
            j=int(np.argmax(Lc))
            if Lc[j]>best: best=float(Lc[j]); at=(ca[j],cb[j]); thr=max(thr,best+tol)
            keep.append(t[U>thr])
        T=np.concatenate(keep)
        if trace: print(len(keep),len(T),best)
        if not len(T): break
        # bisect the longest edge, in the larger of its steps at y=0 and y=1
        V=np.stack([T[...,1],T[...,0]+T[...,1]],-1); E=np.stack([np.abs(V[:,(i+1)%3]-V[:,(i+2)%3]).max(-1) for i in range(3)],1); k=E.argmax(1); ix=np.arange(len(T))
        x,y,z=T[ix,k],T[ix,(k+1)%3],T[ix,(k+2)%3]; m=(y+z)/2; T=np.concatenate([np.stack([x,y,m],1),np.stack([x,m,z],1)])
    return "proven",best,at,count,time.perf_counter()-t0,info
FAMILIES={"Normal":("normal",False),"LogNormal":("normal",True),"Logistic":("logistic",False),"LogLogistic":("logistic",True),
          "Gumbel":("smallest",False),"Weibull":("smallest",True),"GumbelLEV":("largest",False)}
def problem(family,x,c,n,tl,tr):
    """The rows of the data (x of two columns; c 0 failed, 1 running, -1 found failed, 2 in between), cut to their windows; those
    that fill them say nothing and are left out. P.off added to P.L is the log-likelihood of the ages."""
    law,logs=FAMILIES[family]; x=np.asarray(x,float); x=np.stack([x,x],1) if x.ndim==1 else x; c=np.asarray(c); n=np.asarray(n,float); low=0. if logs else -inf
    p=np.where(c==-1,-inf,x[:,0]); q=np.where(c==1,inf,x[:,1]); l,r=np.asarray(tl,float),np.asarray(tr,float)
    if logs:
        with np.errstate(divide="ignore"): p,q,l,r=(np.log(np.maximum(v,0)) for v in(p,q,l,r))
    ex=c==0; p,q=np.maximum(p,l),np.minimum(q,r); says=ex|(p>l)|(q<r); p,q,l,r,n,ex=(v[says] for v in(p,q,l,r,n,ex))
    ends=np.concatenate([v[np.isfinite(v)] for v in(p,q,l,r)])
    if len(ends)==0 or np.ptp(ends)==0: return None
    P=Prob(law,p,q,l,r,n,ex); P.off=P.dens-((n*p)[ex].sum() if logs else 0.); P.logs=logs; return P
def where(P,family,params):
    """(a, b) of a member of the family, from its parameters."""
    u,v=(float(t) for t in params)
    m,s={"Weibull":(np.log(u),1/v) if u>0 and v>0 else (0,1),"LogLogistic":(np.log(u),1/v) if u>0 and v>0 else (0,1)}.get(family,(u,v))
    return P.w/s,(P.y0-m)/s

def L_mp(P,a,b,dps=80):
    import mpmath as mp
    with mp.workdps(dps):
        nm=P.law
        if nm in("smallest","largest") and max(abs(b),abs(a+b))>5000: return -inf   # exp(exp(5000)): slow, but right
        a,b=mp.mpf(float(a)),mp.mpf(float(b))
        def G(z,up):
            if nm=="normal": return mp.ncdf(-z) if up else mp.ncdf(z)
            if nm=="logistic": return 1/(1+mp.exp(z)) if up else 1/(1+mp.exp(-z))
            if nm=="largest": z,up=-z,not up
            return mp.exp(-mp.exp(z)) if up else -mp.expm1(-mp.exp(z))
        def lg(z):
            if nm=="normal": return -z*z/2-mp.log(2*mp.pi)/2
            if nm=="logistic": return -abs(z)-2*mp.log1p(mp.exp(-abs(z)))
            if nm=="largest": z=-z
            return z-mp.exp(z)
        def mass(u,v):
            U=None if u==-inf else a*mp.mpf(float(u))+b; V=None if v==inf else a*mp.mpf(float(v))+b
            c=U if V is None else V if U is None else (U+V)/2
            if c is None: return mp.mpf(1)
            up=c>0; g=lambda z,e:(mp.mpf(e) if z is None else G(z,up))
            return (g(U,1)-g(V,0)) if up else (g(V,1)-g(U,0))
        t=mp.mpf(0)
        for p,q,l,r,n,e in zip(P.p,P.q,P.l,P.r,P.n,P.ex):
            w=mass(l,r); x=mp.log(a)+lg(a*mp.mpf(float(p))+b) if e else mass(p,q)
            if not e:
                if x<=0: return -inf
                x=mp.log(x)
            if w<=0: return -inf
            t+=float(n)*(x-mp.log(w))
        return float(t)
