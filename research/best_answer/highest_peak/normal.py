"""The Normal, whole: boxes in two charts whose edges are the limit laws. normal.md has the argument.

Chart P, (a, b): z = a*y + b, 0<=a<=A, -Z-a<=b<=Z.                 Edge a=0: the flat laws.
Chart T, (h, k): h = a*b, k = a*a, b>=Z, density e^(-h y - k y^2/2). Edge k=0: the exponential laws. And its mirror image.
Beyond: a>=A (one age), and h>=H in chart T.

A box's ceiling: the likelihood at its centre, its slope there times the half-widths, and half of a bound on the second derivative.
Next to an edge, a slope that points down from the edge all over the box shows that nothing there reaches the limit law's value."""
import numpy as np, time
from ceiling import inf, Prob, problem, where, L_mp
from scipy.special import log_ndtr, ndtri
X,W=np.polynomial.legendre.leggauss(48)
def mom(u,v,h,k):
    """log of int_u^v exp(-h(y-u) - k(y^2-u^2)/2) dy when u is finite (from v if not), and the means of y and y^2 under it.
    h, k: columns; u, v: rows. The stretch is cut where the integrand is e^-45 of its highest."""
    h,k=h[:,None],k[:,None]; u,v=np.broadcast_to(u,(len(h),len(u))),np.broadcast_to(v,(len(h),len(v)))
    with np.errstate(all="ignore"):
        pk=np.where(k>0,-h/np.where(k>0,k,1),np.where(h>0,-inf,inf)); pk=np.clip(pk,u,v)          # where it is highest
        g=np.abs(h+k*pk); g=np.where((pk>u)&(pk<v),0.,g); wd=90/(g+np.sqrt(g*g+180*k)+1e-300)     # 45 nats down
        lo,hi=np.maximum(u,pk-wd),np.minimum(v,pk+wd); c,d=(lo+hi)/2,(hi-lo)/2; y=c[...,None]+d[...,None]*X; t=y-pk[...,None]
        e=np.exp(-(h+k*pk)[...,None]*t-k[...,None]*t*t/2)*W; s=e.sum(-1); m1=(e*t).sum(-1)/s; m2=(e*t*t).sum(-1)/s
        ref=np.where(np.isfinite(u),u,v); lg=np.log(s*d)-h*(pk-ref)-k*(pk*pk-ref*ref)/2
    return lg,pk+m1,pk*pk+2*pk*m1+m2,ref
def natural(P,h,k,idx):
    """Shares and their slopes in h and k of the rows idx, at centres (h, k)."""
    p,q,l,r,ex=(v[idx] for v in(P.p,P.q,P.l,P.r,P.ex)); W0,w1,w2,rw=mom(l,r,h,k)
    H,K=h[:,None],k[:,None]; x=np.where(np.isfinite(p),p,0.)
    if (~ex).any():
        pp,qq=np.where(ex,0.,p),np.where(ex,1.,q); R0,m1,m2,rr=mom(pp,qq,h,k)
    else: R0=m1=m2=rr=np.zeros((len(h),len(p)))
    rr=np.where(ex,x,rr); R0=np.where(ex,0.,R0); m1=np.where(ex,x,m1); m2=np.where(ex,x*x,m2)
    v=R0-W0-H*(rr-rw)-K*(rr*rr-rw*rw)/2
    return v,-(m1-w1),-(m2-w2)/2
def open_rows(P,a,b,idx):
    """Shares and slopes in a and b of rows with an open side."""
    p,q,l,r,ex=(v[idx] for v in(P.p,P.q,P.l,P.r,P.ex)); F=P.F; a,b=a[:,None],b[:,None]
    with np.errstate(all="ignore"):
        z=lambda v:np.where(np.isinf(v),v,a*np.where(np.isinf(v),0,v)+b); f=lambda v:np.where(np.isinf(v),0,v); zp=z(p)
        c1,du,dv=F.mass(zp,z(q),a*np.where(ex,1.,q-p),True); c2,eu,ev=F.mass(z(l),z(r),np.full(np.broadcast(a,l).shape,inf),True); z0=np.where(np.isinf(zp),0,zp)
        c1=np.where(ex,np.log(a)+F.lg(z0),c1); ga=np.where(ex,1/a-z0*f(p),du*f(p)+dv*f(q)); gb=np.where(ex,-z0,du+dv)
    return c1-c2,ga-(eu*f(l)+ev*f(r)),gb-(eu+ev)
def bend(P,l,r,zl,zr,dl,dr):
    """At most the second derivative of -log(mass of the window) along a step that moves its ends by dl, dr, over a box where they
    stay on the far sides of zl and zr."""
    F=P.F
    with np.errstate(all="ignore"):
        f=lambda z:np.where(np.isinf(z),0.,np.exp(F.lg(np.where(np.isinf(z),0,z)))); gl,gr=f(zl),f(zr); al=np.where(np.isinf(zl),0,np.abs(zl)); ar=np.where(np.isinf(zr),0,np.abs(zr))
        e=np.where(np.isinf(zl),0,np.exp(log_ndtr(np.where(np.isinf(zl),0,zl))))+np.where(np.isinf(zr),0,np.exp(log_ndtr(-np.where(np.isinf(zr),0,zr))))
        u=(al*gl*dl**2+ar*gr*dr**2)/(1-e)+((gl*dl+gr*dr)/(1-e))**2
    return np.where(((zl<=-1)|np.isinf(l))&((zr>=1)|np.isinf(r))&(e<1),u,inf)
def plane(P,box,c=0.):
    """Chart P. box: a1, a2, b1, b2 (columns), where b is z at y = c: slanted along the line of modes at c. Ceiling, value at the
    centre, and bounds of the slope in a over the box."""
    a1,a2,b1,b2=box; a,beta=(a1+a2)/2,(b1+b2)/2; b=beta-a*c; ra,rb=(a2-a1)/2,(b2-b1)/2; n=P.n; cl=np.isfinite(P.l)&np.isfinite(P.r)
    L=ga=gb=Q=Qa=ea=eb=0*ra; Ra,Rb=ra[:,None],rb[:,None]; D=lambda y:np.abs(y-c)*Ra+Rb; zm=np.maximum(np.maximum(np.abs(b1),np.abs(b2)),np.maximum(np.abs(b1-a2*c),np.abs(b2+a2*(1-c))))[:,None]
    zlow=lambda y:np.minimum(b1[:,None]+a1[:,None]*(y-c),b1[:,None]+a2[:,None]*(y-c)); zhigh=lambda y:np.maximum(b2[:,None]+a1[:,None]*(y-c),b2[:,None]+a2[:,None]*(y-c))
    if cl.any():
        v,vh,vk=natural(P,a*b,a*a,cl); N=n[cl]; p,q,l,r,ex=(x[cl] for x in(P.p,P.q,P.l,P.r,P.ex)); w=np.where(ex,0.,q-p)
        L=L+(v*N).sum(1); ga=ga+((b[:,None]*vh+2*a[:,None]*vk)*N).sum(1); gb=gb+((a[:,None]*vh)*N).sum(1)
        A2=a2[:,None]; zl,zr=zhigh(l),zlow(r)
        def closed(Ra,Rb):
            D=lambda y:np.abs(y-c)*Ra+Rb; far=np.maximum(D(l),D(r)); q1=2*(r-l)*Ra*far+(w*(A2*far+zm*Ra))**2/4     # through the natural chart
            with np.errstate(all="ignore"): q2=np.minimum((Ra/a1[:,None])**2+far**2,bend(P,l,r,zl,zr,D(l),D(r)))   # the row's own concavity
            return (np.minimum(q1,np.where(np.isnan(q2),inf,q2))*N).sum(1)
        Q=Q+closed(Ra,Rb); ea=ea+closed(Ra,0*Rb); eb=eb+closed(0*Ra,Rb)
        # |d2 share / da2| and |d2 / da db|, for the slope in a: means of y^2, and the spread of a y^2 + b y
        o=A2*2+zm; Qa=Qa+(((r-l)*2*(Ra+Rb)+(((r-l)*o)*((r-l)*(o*Ra+A2*Rb)))/2)*N).sum(1)
    op=~cl
    if op.any():
        v,va,vb=open_rows(P,a,b,op); N=n[op]; p,q,l,r,ex=(x[op] for x in(P.p,P.q,P.l,P.r,P.ex)); L=L+(v*N).sum(1); ga=ga+(va*N).sum(1); gb=gb+(vb*N).sum(1)
        e=np.where(np.isfinite(l),l,np.where(np.isfinite(r),r,0.)); one=np.isfinite(l)|np.isfinite(r)
        with np.errstate(all="ignore"): sm=bend(P,l,r,np.where(np.isinf(l),-inf,zhigh(e)),np.where(np.isinf(r),inf,zlow(e)),0*e+1,0*e+1)
        cv=one*np.minimum(1.,sm)*N; Q=Q+(cv*D(e)**2).sum(1); ea=ea+(cv*((e-c)*Ra)**2).sum(1); eb=eb+(cv*Rb**2).sum(1)
        free=~ex&(np.isinf(p)|np.isinf(q)); f=np.where(np.isfinite(p)&free,p,np.where(np.isfinite(q)&free,q,0.))      # one end: |(log G)''| < 1
        Qa=Qa+np.where((~free).any(),inf,((f*D(f)+np.where(one,e*D(e),0.))*N).sum(1))
    s0,s1=np.abs(ga-c*gb)*ra,np.abs(gb)*rb
    return L+s0+s1+Q/2,L,ga+Qa,s0+ea/2>=s1+eb/2   # the slope in a, at most (for c=0 only); whether the side in a costs more
def tilt(P,Z,box):
    """Chart T. box: h1, h2, k1, k2 (columns). Returns the ceiling for the points with b>=Z; whether L falls with k all over the box, so
    that below its edge k=0 it is under the law there; the same out of the corner h=k=0; and whether the side in h costs more."""
    h1,h2,k1,k2=box; h,k=(h1+h2)/2,(k1+k2)/2; rh,rk=(h2-h1)/2,(k2-k1)/2; F=P.F; fin=np.isfinite(P.l); no=~fin
    # l infinite: a unit found failed is at most certain; for any other, what lies beyond Z over what does not
    S,G,g=float(log_ndtr(-Z)),float(log_ndtr(Z)),float(F.lg(np.array(Z))); amax=np.minimum(np.sqrt(k2),h2/Z)[:,None]
    with np.errstate(all="ignore"): const=np.where(P.ex,np.log(amax)+g-G,np.where(np.isinf(P.p),0.,S-G))
    base=(np.where(fin,0,const)*P.n).sum(1); lost=(no&~np.isinf(P.p)).any()
    if not fin.any(): return base,(base<0)&~lost,(base<0)&~lost,rh>=rk
    v,vh,vk=natural(P,h,k,fin); N=P.n[fin]; p,q,l,r,ex=(x[fin] for x in(P.p,P.q,P.l,P.r,P.ex)); H1,K1,Rh,Rk=(x[:,None] for x in(h1,k1,rh,rk))
    run=np.isinf(q); shut=np.isfinite(r); pr=np.where(run,p,0.); qr=np.where(run,0.,q)      # (running to infinity: q=r=inf)
    # beyond an age y0>=0 the density falls at a rate of H=h1+k1*y0 or more, so E t^m <= m!/H^m for t=y-y0
    def beyond(y0,al,be):
        with np.errstate(all="ignore"): H=H1+K1*y0; return np.where(H>0,2*al**2/H**2+12*al*be/H**3+24*be**2/H**4,inf)
    oh,ok=np.where(run,0,qr-p),np.where(run,0,(qr**2-p**2)/2)                               # how far y and y^2/2 go over a range
    def curve(Rh,Rk): return np.where(ex,0.,np.where(run,beyond(pr,Rh+pr*Rk,Rk/2),(oh*Rh+ok*Rk)**2/4))
    c0=curve(Rh,Rk); up=v+np.abs(vh)*Rh+np.abs(vk)*Rk+c0/2
    # a running unit's share is at most -h (p-l), and that on the edge; where that is the lower, it is used
    dl=np.where(run,pr-l,0.); U=np.full(len(h),inf)
    for line in((~ex)&~(up<-H1*dl),(~ex)&~np.isfinite(up)):
        pick=lambda x,y:np.where(line,y,x); v0,h0,k0=pick(v,-h[:,None]*dl),pick(vh,-dl),pick(vk,0.); tot=lambda x:(np.where(line,0.,x)*N).sum(1)
        s0,s1=np.abs((h0*N).sum(1))*rh,np.abs((k0*N).sum(1))*rk; u=base+(v0*N).sum(1)+s0+s1+tot(c0)/2; low=u<U; U=np.where(low,u,U)
        e0,e1=s0+tot(curve(Rh,0*Rk))/2,s1+tot(curve(0*Rh,Rk))/2; side=np.where(low,e0>=e1,side) if low.any() and not low.all() else e0>=e1
    # the slopes over the box: their own change is a difference of two covariances of one sign (y and y^2/2 rise together)
    wh,wk=np.where(shut,r-l,0),np.where(shut,(r**2-l**2)/2,0); one=0*l+1.
    with np.errstate(all="ignore"):
        sd=lambda y0:(np.sqrt(beyond(y0,one,0*one)),np.sqrt(beyond(y0,y0,one/2))); (a,b),(e,f)=sd(l),sd(pr)
        dk=np.where(shut,wk*(wh*Rh+wk*Rk)/4,np.maximum(b*(a*Rh+b*Rk),np.where(run,f*(e*Rh+f*Rk),ok*(oh*Rh+ok*Rk)/4))); dh=np.where(shut,wh*(wh*Rh+wk*Rk)/4,inf)
        every=((vk+dk)*N).sum(1); some=(np.where(run,0.,vk+dk)*N).sum(1); alongh=(np.where(run,-dl,vh+dh)*N).sum(1)
    nn=lambda x:np.where(np.isnan(x),inf,x); every,some,alongh=nn(every),nn(some),nn(alongh)
    falls=(every<0)|(some<0); corner=alongh+np.maximum(some,0)*h2/Z**2<0
    if lost: falls=corner=np.zeros(len(h),bool)
    return U,falls&(k1==0),corner&(k1==0)&(h1==0),side
# ---- B, on the scale of P.L ----------------------------------------------------------------------------------------------
def shares(u,v): return sum(k*np.log(k/(u+v)) for k in(u,v) if k)
def tilt_law(P,h):
    """The likelihood on chart T's edge k=0, h>0, and its slope in h; a found failed unit without a lower limit is certain."""
    fin=np.isfinite(P.l); no=~fin
    if (no&~np.isinf(P.p)).any(): return np.full(len(h),-inf),np.zeros(len(h))
    if not fin.any(): return np.zeros(len(h)),np.zeros(len(h))
    v,vh,_=natural(P,h,0*h,fin); return (v*P.n[fin]).sum(1),(vh*P.n[fin]).sum(1)
def limits(P):
    """[(value, kind, h or None)], best first: one age, flat, and the two exponential laws. inf: no upper limit."""
    out=[]; late,early=P.p>P.l,P.q<P.r; lo,hi=P.p[late].max(initial=-inf),P.q[early].min(initial=inf)
    if lo<=hi:
        if P.ex.any(): return [(inf,"one age",None)]
        out.append((0. if lo<hi else shares(P.n[early&(P.q==hi)].sum(),P.n[late&(P.p==lo)].sum()),"one age",None))
    cl=np.isfinite(P.l)&np.isfinite(P.r); bounded=np.isfinite(P.p)&np.isfinite(P.q); both=np.isinf(P.l)&np.isinf(P.r)
    if not (bounded&~cl).any():
        w=np.where(P.ex,1.,np.where(cl,P.q-P.p,1.))[cl]; out.append(((P.n[cl]*(np.log(w)-np.log(P.r[cl]-P.l[cl]))).sum()+shares(P.n[both&np.isfinite(P.q)].sum(),P.n[both&np.isfinite(P.p)].sum()),"flat",None))
    from scipy.optimize import brentq
    for Q,nm in((P,"falls"),(P.mirrored(),"rises")):
        f=lambda t:float(tilt_law(Q,np.array([np.exp(t)]))[1][0]); g=np.linspace(-14,14,57); v,s=tilt_law(Q,np.exp(g))
        if not np.isfinite(v).any() or not (s!=0).any(): continue
        up=np.flatnonzero((s[:-1]>1e-10*Q.n.sum())&(s[1:]<=0))                              # (not rounding next to 0)
        if len(up): t=brentq(f,g[up[0]],g[up[0]+1],xtol=1e-14); out.append((float(tilt_law(Q,np.array([np.exp(t)]))[0][0]),nm,float(np.exp(t))))
    return sorted(out,key=lambda t:-t[0]) or [(-inf,"",None)]
LAM,LOGK=.79788,.5
def cells(P,A,m1,m2,A2=inf):
    """A<=a<=A2 with the mode m in [m1, m2], a cell with no row's p or q inside: the lemmas, row by row. A2=inf: for all a>=A."""
    m1,m2=m1[:,None],m2[:,None]; best=np.zeros(np.broadcast(m1,P.p).shape); once=0*best; twice=0*best; sinks=0*best; At=A if A2==inf else A2
    own=0*best; push=0*best; F=P.F; octave=A2<inf
    with np.errstate(all="ignore"):
        for p,q,l,r,near,far in((P.p,P.q,P.l,P.r,m1,m2),(-P.q,-P.p,-P.r,-P.l,-m2,-m1)):    # the mode above the row, and the mirror image
            up=near>=q; room=r-q; de=near-q; D=np.maximum(np.minimum(de,room),0); last=np.isinf(far)
            # a range, or a failure with room towards the mode
            quad=A*A*D*(2*de-D)/2; lin=np.where(last,0,LAM*A*D); rg=np.where(quad>=lin,quad,lin); quad=np.where(np.isnan(quad),0,quad)
            half=np.where(D>0,np.log(2/np.where(D>0,D,1))-A*A*D*(4*de-D)/8,inf); one=np.where(room>0,LOGK+np.log(np.maximum(At,1/np.where(room>0,room,1))),inf)
            # a failure at its window's end on the mode's side
            be=1+np.log(np.maximum(1/(q-l),At+At*At*np.where(last,de,far-q)))
            if octave and not last.all():                                                      # (7): the stretch from the mode on, at A and the near end
                z=lambda y:np.where(np.isinf(y),y,A*(np.where(np.isinf(y),0,y)-near)); cut=np.minimum(r,near); zq=z(np.broadcast_to(q,best.shape)); zp,zc=z(np.broadcast_to(p,best.shape)),z(cut)
                sw=np.where(P.ex,np.log(A)+F.lg(np.where(np.isinf(zq),0,zq))-F.mass(zq,zc,A*(cut-q)),F.mass(zp,zq,A*(q-p))-F.mass(zp,zc,A*(cut-p))); sw=np.where(up&(D>0)&~np.isnan(sw)&~(last&(P.ex&(room==0)).any()),sw,inf)
            else: sw=inf
            e=np.where(room>0,np.minimum(np.minimum(half,one),sw),be); u=np.where(P.ex,e,np.minimum(-rg,sw)); on=up&(P.ex|(D>0)); best=np.where(on,u,best)
            once=np.where(on&P.ex&(room>0)&(one<half),1,once); twice=np.where(on&P.ex&(room==0),1,twice)
            sinks=np.where(on,np.where(P.ex,np.where((room>0)&(half<=one),A*A*D*(4*de-D)/4,0),np.where(quad>=lin,2*quad,lin)),sinks)
            own=np.where(on&last&P.ex&(room==0),1,own); push=np.where(on&last,np.where(P.ex,np.where(half<=one,D/2,0),D),push)
        n=P.n; U=(n*best).sum(1); ok=A*(n*push).sum(1)>=(n*own).sum(1)                             # out to m=inf: it falls with m
        if not octave: ok&=(n*(once+2*twice)).sum(1)<=(n*sinks).sum(1)                         # out to a=inf: it falls with a
    return np.where(ok&~np.isnan(U),U,inf)
def by_cells(f,P,thr,most=4000,cut=()):
    """Is f, a ceiling over cells of the mode, under thr everywhere? Cells that are not are halved."""
    o=np.concatenate([v[np.isfinite(v)] for v in(P.p,P.q)]); e=np.unique(np.concatenate([[-inf,-4,-1,-.3,-.1,1.1,1.3,2,5,inf],np.linspace(0,1,41),o,cut])); x,y=e[:-1],e[1:]; n=0
    while len(x):
        n+=len(x); bad=~(f(x,y)<thr); x,y=x[bad],y[bad]
        if n>most: return False
        with np.errstate(all="ignore"): m=np.where(np.isinf(x),2*y-1,np.where(np.isinf(y),2*x,(x+y)/2))
        x,y=np.concatenate([x,m]),np.concatenate([m,y])
        if len(x) and np.abs(x[np.isfinite(x)]).max(initial=0)>1e5: return False
    return True
def far_tail(P,Z,A,H):
    """b>=Z, a<=A, h=a*b>=H."""
    p,q,l,r,n=P.p,P.q,P.l,P.r,P.n; F=P.F; z0=max(Z,H/A); g,G,S_=float(F.lg(np.array(z0))),float(log_ndtr(z0)),float(log_ndtr(-z0))
    with np.errstate(all="ignore"):
        D=p-l; fin=np.isfinite(l); own=fin&P.ex&(D==0); k=min(A*A,(H/Z)**2)
        u=np.where(P.ex,np.where(D>0,np.log(2/D)-H*D/2,1+np.log(np.maximum(1/(r-l),(H+k*p)*(1+1/Z)))),-H*D)
        u=np.where(fin,u,np.where(P.ex,np.log(A)+g-G,np.where(np.isinf(p),0,S_-G))); E=np.where(fin,np.where(P.ex,D/2,D),np.where((P.ex|np.isfinite(p))&(H>=Z*A),z0/A,0.))
    return (n*u).sum() if 2*(n*own).sum()<=H*(n*E).sum() else inf
class Touch:
    """Ranges that only touch, at the age c. As a grows with s=a*c+b fixed, L goes to T(s) = u log G(s) + v log S(s), highest at s*,
    where it is B. A window or range that ends at another age, a distance d from c, has lost G(s-a*d) or S(s+a*d): its own term in L-T."""
    def __init__(t,P,c):
        t.P,t.c=P,c; late,early=P.p>P.l,P.q<P.r; t.u,t.v=P.n[early&(P.q==c)].sum(),P.n[late&(P.p==c)].sum(); t.s=float(ndtri(t.u/(t.u+t.v))); t.B=shares(t.u,t.v)
        o=np.concatenate([x[np.isfinite(x)] for x in(P.p,P.q,P.l,P.r)]); o=np.abs(o[o!=c]-c); t.d=o.min() if len(o) else 1.
        kind=lambda lo,hi:"S" if lo==c else "G" if hi==c else "1"; t.terms=[]; t.square=[]; t.beyond=[]; t.open=[]
        for p,q,l,r,n in zip(P.p,P.q,P.l,P.r,P.n):
            if l>c or r<c:                                                                     # the mode outside its window: at most 0, and it loses
                if l>c and q<r: t.beyond.append(("R",l-c,q-c,r-c,n))
                if r<c and p>l: t.beyond.append(("L",c-r,c-p,c-l,n))
                continue
            far=lambda lo,hi:[x for x in(("L",round(float(c-lo),13)) if np.isfinite(lo) and lo<c else None,("R",round(float(hi-c),13)) if np.isfinite(hi) and hi>c else None) if x]
            t.terms+=[(k,n,kind(p,q)) for k in far(p,q)]+[(k,-n,kind(l,r)) for k in far(l,r)]
            if kind(p,q)!=kind(l,r): t.open.append((far(l,r),n))
            if kind(p,q)!=kind(l,r): t.square+=[((j,k),n) for j in far(l,r) for k in far(l,r)]    # -log(1-x) <= x + x^2 up to x=1/2
    def T(t,s): return t.u*log_ndtr(s)+t.v*log_ndtr(-s)
    def over(t,a,s1,s2):
        """A ceiling for all a' >= a and s in [s1, s2] (arrays): T(s) and what the windows have lost."""
        U=np.where(s2<t.s,t.T(s2),np.where(s1>t.s,t.T(s1),t.B))
        for far,n in t.open:
            y=sum(np.exp(log_ndtr((s2 if k=="L" else -s1)-a*d)) for k,d in far); U=U+np.where(y<=.5,n*(y+y*y),inf)
        return U
    def under(t,a,s1,s2):
        """Is L < B for every a' >= a and s in [s1, s2]? Losses against gains, each a product of terms, compared at a where the ratio falls with a."""
        z=lambda k,s:a*k[1]-s if k[0]=="L" else a*k[1]+s; m=max(abs(s1),abs(s2)); G=lambda s:np.exp(log_ndtr(s))
        if a*t.d-m<1 or 2*G(m-a*t.d)/G(-m)>.5: return False
        wt=dict(zip("1GS",[lambda s:1.,lambda s:1/G(s),lambda s:1/G(-s)])); N={}
        for k,n,w in t.terms: N[k]=N.get(k,0)+n*(min if n>0 else max)(wt[w](s1),wt[w](s2))
        gains=[((k,),-v) for k,v in N.items() if v<0]+t.square; room=t.B-max(t.T(s1),t.T(s2)) if not s1<=t.s<=s2 else 0.
        if sum(g*np.prod([max(np.exp(log_ndtr(-z(k,s))) for s in(s1,s2)) for k in ks]) for ks,g in gains)<room: return True
        if s1==t.s or s2==t.s:                                    # c1*x*e - c2*x^2 <= c1^2 e^2/(4 c2): for ends with nothing left at s* itself
            f=lambda s:(lambda h:h*(h+s))(np.exp(-s*s/2-.9189385332046727-log_ndtr(s))); c2=(t.u*f(s2)+t.v*f(-s1))/2; lam=lambda s:np.exp(-s*s/2-.9189385332046727); new=[]
            zero=[ks[0] for ks,g in gains if len(ks)==1 and abs(sum(n*wt[w](t.s) for k,n,w in t.terms if k==ks[0]))<1e-9*t.P.n.sum()]
            for ks,g in gains:
                if len(ks)==1 and ks[0] in zero:
                    c1=sum(abs(n)*(lam(0) if s1<=0<=s2 else max(lam(s1),lam(s2)))*max(wt[w](s1),wt[w](s2))**2 for k,n,w in t.terms if k==ks[0] and w!="1"); new.append((ks*2,c1**2*len(zero)/(4*c2)))
                else: new.append((ks,g))
            gains=new
        lo=lambda k:min(log_ndtr(-z(k,s)) for s in(s1,s2)); hi=lambda k:max(log_ndtr(-z(k,s)) for s in(s1,s2))
        refs=[(np.log(v)+lo(k),k[1]**2,[k[1]*(z(k,s)+.8) for s in(s1,s2)],k) for k,v in N.items() if v>0]
        for side,l,q,r,n in t.beyond:
            zl,zq,zr=([z((side,x),s) for s in(s1,s2)] for x in(l,q,r))
            if min(zl)>=0: refs.append((min(log_ndtr(-y)-log_ndtr(-x) for x,y in zip(zl,zq))+np.log(n*(1-np.exp(max(log_ndtr(-y)-log_ndtr(-x) for x,y in zip(zq,zr))))),q*q-l*l,[q*(y+.8)-l*x for x,y in zip(zl,zq)],None))
        for v,D2,rate,k in refs:                                                                # x < hazard at x < x + .8
            tot=0.
            for ks,g in gains:
                ok=k and len(ks)==1 and ks[0][1]>=k[1] and all(z(ks[0],s)>=z(k,s) for s in(s1,s2))   # the hazard rises: farther out, and faster
                if not ok and (sum(j[1]**2 for j in ks)<D2 or any(sum(j[1]*z(j,s) for j in ks)<f for s,f in zip((s1,s2),rate))): tot=inf; break
                tot+=g*np.exp(sum(hi(j) for j in ks)-v)
            if tot<1: return True
        return False
    def reach(t,a,w=.02,m=40):
        """The stretch of s around s* where L < B for all a' >= a."""
        out=[]
        for sg in(-1,1):
            k=0
            while k<m and t.under(a,*sorted((t.s+sg*k*w,t.s+sg*(k+1)*w))): k+=1
            out.append(t.s+sg*k*w)
        return tuple(out) if out[0]<t.s<out[1] else None
    def above(t):
        """A member above B, far out, if there is one there: near s*, one Newton step along s, as the gain can be of second order."""
        import mpmath as mp
        for d in(3,4,6,8,12,16,24,40):
            with mp.workdps(60+d*d):
                u,v=mp.mpf(float(t.u)),mp.mpf(float(t.v)); B=u*mp.log(u/(u+v))+v*mp.log(v/(u+v)); G=lambda z:mp.erfc(-z/mp.sqrt(2))/2; g=lambda z:mp.exp(-z*z/2)/mp.sqrt(2*mp.pi); at=mp.mpf(t.s)
                for _ in range(8): at-=(G(at)-u/(u+v))/g(at)
                hz=lambda z:g(z)/G(z); c=u*hz(at)*(hz(at)+at)+v*hz(-at)*(hz(-at)-at); a=mp.mpf(float(d/t.d))
                for step in(0,1):
                    b=at-a*mp.mpf(float(t.c)); L=D=mp.mpf(0)
                    for p,q,l,r,n in zip(t.P.p,t.P.q,t.P.l,t.P.r,t.P.n):
                        for x,y,sg in((p,q,1),(l,r,-1)):
                            lo=a*mp.mpf(float(x))+b if np.isfinite(x) else None; hi=a*mp.mpf(float(y))+b if np.isfinite(y) else None
                            m=(G(-lo) if lo is not None else 1)-(G(-hi) if hi is not None else 0) if lo is not None and lo>0 else (G(hi) if hi is not None else 1)-(G(lo) if lo is not None else 0)
                            L+=sg*float(n)*mp.log(m); D+=sg*float(n)*((g(hi) if hi is not None else 0)-(g(lo) if lo is not None else 0))/m
                    if L>B: return float(a),float(b)
                    at=at+D/c
    def ends(t,A,near):
        """For a>=A, m within d/2 of c and s outside near=(s1, s2): a ceiling."""
        with np.errstate(all="ignore"): return max(t.T(near[0]),t.T(near[1]))-(t.u+t.v)*np.log(1-2*np.exp(log_ndtr(-A*t.d/2)))
def counted(P):
    """What the counts alone allow: in each window, of ranges that lie on both sides of some age only the best shares can be had.
    And whether a row beside those is left, which every member gives less than 1."""
    S=0.; rest=False
    for w in set(zip(P.l,P.r)):
        j=(P.l==w[0])&(P.r==w[1]); p,q,n=P.p[j],P.q[j],P.n[j]
        if P.ex[j].any(): return inf,False
        cuts=[(shares(n[q<=t].sum(),n[p>=t].sum()),bool(((q>t)&(p<t)).any()),t) for t in np.concatenate([p,q]) if np.isfinite(t)]; b=min(cuts); S+=min(b[0],0.); rest|=b[1] or b[0]>=0
    return S,rest
def common(P,c):
    """Ranges that touch at c, seen as if all in one window: does that raise every share? None if they do not all fit one, else whether some
    member falls short of the best split for certain."""
    E=(P.q==c)&(P.q<P.r); T=(P.p==c)&(P.p>P.l); lo,hi=P.l[T].max(),P.r[T].max()
    if lo>P.l[E].min() or hi>P.r[E].min(): return None
    return bool((~(E|T)).any() or (P.p[E]!=lo).any() or (P.l[E]!=lo).any() or (P.r[E]!=hi).any() or (P.q[T]!=hi).any() or (P.r[T]!=hi).any() or (P.l[T]!=lo).any())
class Flat:
    """The flat laws: (a, b) with a -> 0. The likelihood there is the best one's plus a S1 + a^2 S2, less what b is away from the best b."""
    def __init__(f,P):
        f.P=P; cl=f.cl=np.isfinite(P.l)&np.isfinite(P.r); f.n=P.n[cl]; p,q,l,r=(v[cl] for v in(P.p,P.q,P.l,P.r)); N=f.n
        f.w=(q-p,r-l); f.V=((q-p)**2/12,(r-l)**2/12); f.c1=float((N*((l+r)-(p+q))/2).sum()); f.c2=float((N*((l*l+l*r+r*r)-(p*p+p*q+q*q))/6).sum())
        if abs(f.c1)<1e-13*N.sum(): f.c1=0.
        both=np.isinf(P.l)&np.isinf(P.r); f.u,f.v=P.n[both&np.isfinite(P.q)].sum(),P.n[both&np.isfinite(P.p)].sum(); f.b=float(ndtri(f.u/(f.u+f.v))) if f.u+f.v else 0.
        run=np.isfinite(P.l)&np.isinf(P.r); f.run=float((P.n*np.where(run,P.p-np.where(run,P.l,0),0.))[run].sum())
        one=~cl&~both; up=one&np.isfinite(P.l); f.up=float((P.n*np.where(up,P.p-np.where(up,P.l,0),0.))[up].sum()); dn=one&np.isfinite(P.r); f.dn=float((P.n[dn]*(P.r-P.q)[dn]).sum())
        f.pp,f.qq=float((P.n*np.where(np.isfinite(P.p),P.p,0))[both&np.isfinite(P.p)].sum()),float((P.n*np.where(np.isfinite(P.q),P.q,0))[both&np.isfinite(P.q)].sum())
    def curve(f,lo,hi,h,k):
        """Half the second derivative along (h, k) over h^2, |slope/h| of the exponent in [lo, hi]: what the ranges have, less the windows."""
        d=lambda w:np.exp((abs(h)+k)*w); return float((f.n*(hi**2*d(f.w[0])*f.V[0]-lo**2/d(f.w[1])*f.V[1])).sum())/2
    def column(f,a0,Z,m=120):
        """0<a<=a0, |b|<=Z+a0: under the flat law all over?"""
        lamS=lambda b:float(np.exp(-b*b/2-.9189385332046727-log_ndtr(-b))); e=np.linspace(-Z-a0,Z+a0,m+1); T=lambda b:f.u*log_ndtr(b)+f.v*log_ndtr(-b)
        for b1,b2 in zip(e[:-1],e[1:]):
            lo,hi=(0. if b1<=0<=b2 else min(abs(b1),abs(b2))),max(abs(b1),abs(b2)); S2=f.c2+f.curve(max(lo-a0,0),hi+a0,hi*a0,a0*a0)
            S1=max(b1*f.c1,b2*f.c1)-(f.up+f.pp)*lamS(b1)-f.dn*lamS(-b2-a0)+f.qq*lamS(-b1); room=0. if not f.u+f.v or b1<=f.b<=b2 else T(f.b)-max(T(b1),T(b2))
            if not (S1+a0*S2<0 and S1<=0 or S1==0 and S2<0 or a0*max(S1,0)+a0*a0*max(S2,0)<room): return False
        return True
    def corner(f,Z,h0):
        """b>=Z, 0<h=ab<=h0. (A row with no lower limit has at most 0 there, and at most log S(Z)/G(Z) if it was seen alive.)"""
        if f.v and not f.v*(log_ndtr(-Z)-log_ndtr(Z))<shares(f.u,f.v): return False
        first=f.c1-f.run; first=0. if abs(first)<1e-13*f.P.n.sum() else first; z=h0/Z**2; return first<=0 and max(f.c2,0)/Z**2+f.curve(max(1-z,0),1+z,h0,h0*z)<0
# ---- the whole half-plane ------------------------------------------------------------------------------------------------
def value(P,a,b,Z=6.):
    """L at (a, b), one or many, by the formula that keeps its digits: far out in a tail, through chart T's."""
    a,b=np.atleast_1d(np.asarray(a,float)),np.atleast_1d(np.asarray(b,float)); out=np.full(len(a),-inf); cl=np.isfinite(P.l)&np.isfinite(P.r)
    M=P.mirrored() if (a+b<=-Z).any() else P
    for Q,on,bb in((P,b>=Z,b),(M,(a+b<=-Z)&(b<Z),-(a+b)),(P,(b<Z)&(a+b>-Z),b)):
        if not on.any(): continue
        x,y=a[on],bb[on]; tail_=Q is M or (b[on]>=Z).all(); idx=np.isfinite(Q.l) if tail_ and (y>=Z).all() else np.isfinite(Q.l)&np.isfinite(Q.r); v=np.zeros(len(x))
        if idx.any(): v=v+(natural(Q,x*y,x*x,idx)[0]*Q.n[idx]).sum(1)
        if (~idx).any(): v=v+(open_rows(Q,x,y,~idx)[0]*Q.n[~idx]).sum(1)
        out[on]=np.where(np.isfinite(v),v,-inf)
    return out
def first(P,tries=3):
    """A good member to start from: the best humps of a grid, climbed. It proves nothing."""
    from scipy.optimize import minimize
    A=np.repeat(np.geomspace(.02,300,26)[:,None],25,1); o=np.array([.7,1.5,3,6,12,25.]); B=np.concatenate([o[::-1]*np.ones((26,1)),-A[:,:13]*np.linspace(0,1,13),-A[:,:6]-o],1); V=P.L(A,B)
    p=np.pad(V,1,constant_values=-inf); hump=np.isfinite(V)
    for i in(-1,0,1):
        for j in(-1,0,1):
            if i or j: hump&=V>=np.roll(p,(i,j),(0,1))[1:-1,1:-1]
    best=(-inf,None)
    for v,a,b in sorted(zip(V[hump],A[hump],B[hump]),reverse=True)[:tries]:
        t=max(1.,.1*abs(b)); f=lambda u:-float(P.L(np.array(a*np.exp(u[0])),np.array(b+t*u[1]))); x=np.zeros(2)
        for _ in range(2): x=minimize(f,x,method="Nelder-Mead",options=dict(maxfev=300,xatol=1e-10,fatol=1e-12)).x
        at=(a*np.exp(x[0]),b+t*x[1]); v=float(value(P,*at)[0])
        if v>best[0]: best=(v,at)
    return best
def decide(P,start=None,tol=1e-6,Z=6.,budget=400_000,at=None):
    """What is proven, with the best value found: 'highest' (nothing is above it by more than tol), 'none' (nothing reaches B),
    'none by tol' (nothing is above B by more than tol), 'no limit', 'open: ...'."""
    t0=time.perf_counter(); lim=limits(P); B=lim[0][0]; info=dict(B=B,law=lim[0][1])
    if B==inf: return "no limit",inf,None,0,info
    # every row is a probability, and less than 1 for every member
    if B>-1e-12 and not P.ex.any(): return "none",0.,None,0,info
    S,rest=counted(P)
    lo,hi=P.p[P.p>P.l].max(initial=-inf),P.q[P.q<P.r].min(initial=inf); short=common(P,lo) if lo==hi else None
    if short is not None: info["common"]=True; return ("none" if short else "highest"),shares(P.n[(P.q==lo)&(P.q<P.r)].sum(),P.n[(P.p==lo)&(P.p>P.l)].sum()),None,0,info
    if rest and S<=B+1e-12*max(1,abs(B)): info["counted"]=True; return "none",B,None,0,info     # B is S: only the limit has every share at its best
    if start is None: start,at=first(P)
    M=P.mirrored(); best=[start,at]; count=[0,0]; lo,hi=P.p[P.p>P.l].max(initial=-inf),P.q[P.q<P.r].min(initial=inf); t=Touch(P,lo) if lo==hi else None; reached=t.above() if t and t.B>B-1e-9 else None
    def member(v,a,b,Q):
        j=int(np.argmax(v))
        if v[j]>best[0]: v=v.copy(); v[j]=float(value(Q,a[j],b[j])[0])
        if v[j]>best[0]: best[:]=[float(v[j]),(float(a[j]),float(b[j])) if Q is P else (float(a[j]),float(-a[j]-b[j]))]
    def run(strict):
        """Every region under the threshold? strict: under B, with the edges' slopes; else within tol of the best."""
        thr=lambda:B-1e-12*max(1,abs(B)) if strict else max(best[0],B)+tol
        if not strict and best[0]>B+1e-9: thr=lambda:best[0]+tol
        near=[(a,t.reach(a)) for a in np.array([1.5,2,2.5,3,4,5,6,8,12,16])/t.d] if t and strict and t.B>B-1e-9 else []; near=[x for x in near if x[1]]
        if t and strict and t.B>B-1e-9 and not near: return "one age"
        def steep(A,A2):
            f=lambda x,y:cells(P,A,x,y,A2)
            if not t: return by_cells(f,P,thr())
            ok=[s for a,s in near if a<=A] if near else [(t.s,t.s)]
            if not ok or not t.ends(A,ok[-1])<thr(): return False
            w=t.d/2; return by_cells(lambda x,y:np.where((x>=t.c-w)&(y<=t.c+w),-inf,f(x,y)),P,thr(),cut=(t.c-w,t.c+w))
        A=8.
        while not steep(A,inf):
            A*=2
            if A>1e8: return "one age"
        while A>8 and steep(A/2,A): A/=2
        info["A"]=A; H=[]                                                                     # beyond h=H in the tails
        for Q in(P,M):
            h=16.
            while not far_tail(Q,Z,A,h)<thr():
                h*=2
                if h>1e6: return "far tail"
            H.append(h)
        f=Flat(P) if strict and lim[0][1]=="flat" else None; flat=next((x for x in(.05,.02,.01,.005,.002) if f.column(x,Z)),0.) if f else 0.; As=1. if t else 8.
        # chart P
        ga=np.concatenate([[0],np.geomspace(.05,8,9)]); ga=np.unique(np.concatenate([ga[ga<As],[As],[flat] if flat else []])); bx=[]
        for a1,a2 in zip(ga[:-1],ga[1:]):
            g=np.linspace(-Z-a2,Z,max(3,int(np.ceil((2*Z+a2)/max(1.5,a2/2)))+1)); bx.append(np.stack([0*g[1:]+a1,0*g[1:]+a2,g[:-1],g[1:]]))
        q=[("P",P,np.concatenate(bx,1),0.)]
        if A>As:   # slanted along the mode of the best member, or the age where ranges touch
            c=lo if t else float(np.clip(-best[1][1]/best[1][0],0,1)) if best[1] else .5; bx=[]
            for a1,a2 in zip(*(lambda g:(g[:-1],g[1:]))(np.geomspace(As,A,int(round(np.log2(A/As)))+1))):
                g=np.linspace(-Z-a2*(1-c),Z+a2*c,max(4,int(np.ceil((2*Z+a2)/4))+1)); bx.append(np.stack([0*g[1:]+a1,0*g[1:]+a2,g[:-1],g[1:]]))
            q.append(("S",P,np.concatenate(bx,1),c))
        for Q,h in((P,H[0]),(M,H[1])):
            gh=np.concatenate([[0],np.geomspace(.02,h,max(4,int(np.ceil(np.log2(h/.02)))+1))]); bx=[]
            for h1,h2 in zip(gh[:-1],gh[1:]): bx.append([h1,h2,0,min((h2/Z)**2,A*A)])
            bx=np.array(bx).T
            if strict and lim[0][1]=="flat":
                h0=next((x for x in(gh[4],gh[2],gh[1]) if Flat(Q).corner(Z,x)),0.); bx=bx[:,bx[1]>h0]
            q.append(("T",Q,bx,0.))
        for ch,Q,box,c in q:
            while box.shape[1]:
                count[ch=="T"]+=box.shape[1]
                if sum(count)>budget: return "budget in chart "+ch
                keep=[]
                for i in range(0,box.shape[1],4000):
                    x=box[:,i:i+4000]
                    if ch!="T":
                        a=(x[0]+x[1])/2; b=(x[2]+x[3])/2-a*c; U,L,hi,side=plane(P,x,c); out=(x[2]-c*x[1]>=Z)|(x[3]+x[1]*(1-c)<=-Z); member(np.where(np.isfinite(L),L,-inf),a,b,P)
                    else:
                        h,k=(x[0]+x[1])/2,(x[2]+x[3])/2; U,falls,corner,side=tilt(Q,Z,x); out=(x[1]<=Z*np.sqrt(x[2])); a=np.sqrt(k); b=h/a
                        ok=U>=thr()
                        if ok.any(): member(np.where(ok,Q.L(a,b),-inf),a,b,Q)
                    if strict and best[0]>B+1e-9*max(1,abs(B)): return "a member is above B"
                    bad=~(U<thr())&~out
                    if ch=="P":
                        bad&=~((x[0]==0)&(hi<0))                                          # down from the flat laws' edge
                        if flat: bad&=~(x[1]<=flat)
                    if ch=="S":
                        if t: bad&=~(t.over(x[0],x[2],x[3])<thr())
                        for a0,(s1,s2) in near: bad&=~((x[0]>=a0)&(x[2]>=s1)&(x[3]<=s2))
                    if ch=="T": bad&=~(falls|corner)                                      # from the tilted laws', and from the corner
                    x=x[:,bad]
                    if not x.shape[1]: continue
                    s=side[bad]; m0,m1=(x[0]+x[1])/2,(x[2]+x[3])/2
                    keep+= [np.stack([x[0],np.where(s,m0,x[1]),x[2],np.where(s,x[3],m1)]),np.stack([np.where(s,m0,x[0]),x[1],np.where(s,x[2],m1),x[3]])]
                box=np.concatenate(keep,1) if keep else box[:,:0]
        return "done"
    if best[0]<=B+1e-9*max(1,abs(B)) and np.isfinite(B) and not reached:
        r=run(True); info["strict"]=r
        if r=="done": info.update(boxes=tuple(count),t=time.perf_counter()-t0); return "none",B,None,sum(count),info
        count[:]=[0,0]
    r=run(False); info.update(boxes=tuple(count),t=time.perf_counter()-t0,why=r)
    if r!="done": return "open: "+r,best[0],best[1],sum(count),info
    if best[0]>B+1e-9*max(1,abs(B)): reached=None                                            # (a better one, nearer)
    if reached: info["reached"]=reached; best=[max(best[0],B),reached]
    return ("highest" if B==-inf or reached or best[0]>B+1e-9*max(1,abs(B)) else "none by tol"),best[0],best[1],sum(count),info
