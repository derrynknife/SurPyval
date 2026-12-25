"""Logistic, LogLogistic, Weibull, Gumbel and GumbelLEV, whole, in ball arithmetic. laws.md has the argument; certify.py does the Normal.

Two laws do for all five: the logistic, and the smallest-value law (Gumbel, Weibull); GumbelLEV is its mirror image.
certify(family, x, c, n, tl, tr) -> (verdict, value, information). Verdicts: 'highest', 'none', 'no limit', 'open: ...'."""
import time
from fractions import Fraction
import numpy as np
from flint import arb, ctx
import certify as base
from certify import INF, PREC, Open, arb, half, low, one, shares, sq, top, zero, counted
from ceiling import problem
from normal import limits
def exp(x): return x.exp()
class Logistic:
    """g = G S. rho = (log g)' = S - G, kappa = -rho' = 2 G S.

    loss(up, near, far): log of G(near)/G(far) for an end below the mode (up), of S(near)/S(far) for one above it. rise(up, z, s): how much log g
    rises from z on going s towards the mode."""
    name="logistic"; lamG=lamS=half; ZU=ZL=2.; K=arb("1.2716"); sym=True
    G=staticmethod(lambda z:1/(1+exp(-z))); S=staticmethod(lambda z:1/(1+exp(z)))
    g=staticmethod(lambda z:1/((1+exp(z))*(1+exp(-z)))); lg=staticmethod(lambda z:-z-2*(1+exp(-z)).log()); rho=staticmethod(lambda z:(1-exp(z))/(1+exp(z))); kap=staticmethod(lambda z:2/((1+exp(z))*(1+exp(-z))))
    hS=G; hG=S                                                       # the hazards g/S and g/G
    kmax=staticmethod(lambda lo,hi:half); k1max=staticmethod(lambda lo,hi:arb("0.1925")); rmax=staticmethod(lambda lo,hi:one); mean_k=staticmethod(lambda zl:half); dS=staticmethod(lambda hi:one/4); dG=one/4
    gS=gG=g                                                          # -(log S)'' and -(log G)''
    quant=staticmethod(lambda u,v:(arb(u)/v).log())
    loss=staticmethod(lambda up,near,far:((1+exp(-far))/(1+exp(-near))).log() if up else ((1+exp(far))/(1+exp(near))).log())
    rise=staticmethod(lambda up,z,s:Logistic.lg(z+s if up else z-s)-Logistic.lg(z))
class Smallest:
    """w = e^z: g = w e^-w, S = e^-w. rho = 1 - w, kappa = w."""
    name="smallest"; lamG=arb("0.5819"); lamS=one; ZU=1.5; ZL=2.; K=arb("2.0512"); sym=False
    G=staticmethod(lambda z:-(-exp(z)).expm1()); S=staticmethod(lambda z:exp(-exp(z))); g=staticmethod(lambda z:exp(z-exp(z))); lg=staticmethod(lambda z:z-exp(z)); rho=staticmethod(lambda z:1-exp(z)); kap=staticmethod(exp)
    hS=staticmethod(exp); hG=staticmethod(lambda z:exp(z)/exp(z).expm1())
    kmax=staticmethod(lambda lo,hi:exp(hi)); k1max=staticmethod(lambda lo,hi:exp(hi)); rmax=staticmethod(lambda lo,hi:top(one,exp(hi)-1)); mean_k=staticmethod(lambda zl:exp(zl)+1); dS=staticmethod(lambda hi:exp(hi)); dG=half
    gS=staticmethod(exp); gG=staticmethod(lambda z:(lambda h,w:h*(h-1+w))(exp(z)/exp(z).expm1(),exp(z)))
    quant=staticmethod(lambda u,v:(-(arb(v)/(u+v)).log()).log())
    loss=staticmethod(lambda up,near,far:(Smallest.G(near)/Smallest.G(far)).log() if up else exp(near)*(far-near).expm1())
    rise=staticmethod(lambda up,z,s:s-exp(z)*s.expm1() if up else -s-exp(z)*(-s).expm1())
LAWS={"Logistic":(Logistic,0),"LogLogistic":(Logistic,1),"Gumbel":(Smallest,0),"Weibull":(Smallest,1),"GumbelLEV":(Smallest,0)}
class Data(base.Data):
    def __init__(s,family,x,c,n,tl,tr):
        law,log=LAWS[family]; super().__init__("LogNormal" if log else "Normal",x,c,n,tl,tr); s.law=law; s.lev=family=="GumbelLEV"
    def mirrored(s): o=super().mirrored(); o.law=s.law; return o
    def at(s,a,b,rows=None):
        """The share of each row at (a, b), and its slopes in a and b."""
        t,M,F=s.t,s.M,s.law; z=[a*v+b for v in t]; up=[float(v)>0 for v in z]; e=[F.S(v) if u else F.G(v) for v,u in zip(z,up)]; g=[F.g(v) for v in z]
        def mass(u,v):
            if u<0 and v==M: return one,zero,zero
            if u<0: m=1-e[v] if up[v] else e[v]; return m,g[v]*t[v]/m,g[v]/m
            if v==M: m=e[u] if up[u] else 1-e[u]; return m,-g[u]*t[u]/m,-g[u]/m
            m=e[u]-e[v] if up[u] else 1-e[u]-e[v] if up[v] else e[v]-e[u]; return m,(g[v]*t[v]-g[u]*t[u])/m,(g[v]-g[u])/m
        out=[]
        for p,q,l,r,n,ex in rows or s.rows:
            W,wa,wb=mass(l,r)
            if ex: h=F.rho(z[p]); out.append(((a*g[p]/W).log(),1/a+h*t[p]-wa,h-wb))
            else: R,ra,rb=mass(p,q); out.append(((R/W).log(),ra-wa,rb-wb))
        return out
def total(v,rows,i=0): return sum((x[i]*w[4] for x,w in zip(v,rows)),zero)
class Sum:
    """A box's ceiling, row by row: value, slopes, and the second derivative's bound, with its parts for each side alone."""
    def __init__(o): o.L=o.x=o.y=o.Q=zero; o.e=[0.,0.]
    def add(o,n,v,x,y,cost,R,cap):
        q=cost(*R); capped=cap and not v+abs(x)*R[0]+abs(y)*R[1]+q/2<0       # a range has at most 0: the better bound here
        for i,(z,c) in enumerate(((x,cost(R[0],zero)),(y,cost(zero,R[1])))): o.e[i]+=float(n*(c/2+(abs(z)*R[i] if capped else 0)))
        if capped: return
        o.L+=n*v; o.x+=n*x; o.y+=n*y; o.Q+=n*q
    def top(o,R): s0,s1=abs(o.x)*R[0],abs(o.y)*R[1]; x,y=float(s0)+o.e[0],float(s1)+o.e[1]; return o.L+s0+s1+o.Q/2,x>=y if x==x and y==y and x+y<INF else None
# ---- charts P and S: (a, beta), beta = a c + b ---------------------------------------------------------------------------
def bend(F,zl,zr,dl,dr):
    """At most the second derivative of -log(mass) of a window whose ends stay below zl <= -1.32 and above zr >= 1.32, where |g'| falls outwards."""
    if zl is not None and not zl<=-1.32 or zr is not None and not zr>=1.32: return None
    e=(F.G(zl) if zl is not None else 0)+(F.S(zr) if zr is not None else 0); u=v=zero
    for z,d in((zl,dl),(zr,dr)):
        if z is not None: k=F.g(z); u=u+k*abs(F.rho(z))*sq(d); v=v+k*d
    return u/(1-e)+sq(v/(1-e))
def plane(s,box,c,edge=False):
    a1,a2,b1,b2=(arb(v) for v in box); C=arb(c); a=(a1+a2)/2; b=(b1+b2)/2-a*C; R=(a2-a1)/2,(b2-b1)/2; Ra,Rb=R; t,M,F=s.t,s.M,s.law; memo={}; T=Sum(); down=zero; edge=edge and box[0]==0 and c==0
    D=lambda i,ra=Ra,rb=Rb:abs(t[i]-C)*ra+rb; hi=lambda i:top(b2+a1*(t[i]-C),b2+a2*(t[i]-C)); lo=lambda i:low(b1+a1*(t[i]-C),b1+a2*(t[i]-C))
    for (v,va,vb),(p,q,l,r,n,ex) in zip(s.at(a,b),s.rows):
        if l>=0 and r<M:
            if (l,r) not in memo: h=(lo(l),hi(r)); memo[l,r]=(hi(l),lo(r),t[r]-t[l],F.kmax(*h),F.k1max(*h),F.rmax(*h),F.mean_k(hi(l)))
            zl,zr,w,k,k1,rm,mk=memo[l,r]; wr=zero if ex else t[q]-t[p]
            def cost(ra,rb):
                far=top(D(l,ra,rb),D(r,ra,rb)); x=sq(wr*(k*a2*far+rm*ra))/4+w*(k1*a2*sq(far)+2*k*far*ra)
                if a1>0: x=x.min(sq(ra/a1)+mk*sq(far))
                y=bend(F,zl,zr,D(l,ra,rb),D(r,ra,rb)); return x if y is None else x.min(y)
            if edge: far=top(D(l),D(r)); down=down+n*(va+w*far*(k1*a2+k)+w*k*Ra+w*(k*a2+rm)*w*(k*a2*far+rm*Ra)/2)
        elif l>=0 or r<M:
            i=l if l>=0 else r; k=F.dS(hi(i)) if l>=0 else F.dG; y=bend(F,hi(i) if l>=0 else None,lo(i) if r<M else None,one,one); k=k if y is None else k.min(y); cost=lambda ra,rb:k*sq(D(i,ra,rb))
        else: cost=lambda ra,rb:zero
        if edge and not (l>=0 and r<M):
            if ex or p>=0 and q<M: edge=False
            else: down=down+n*(va+sum((t[i]*D(i)*(F.dS(hi(i)) if i in(p,l) else F.dG) for i in(p,q,l,r) if 0<=i<M),zero))
        T.add(n,v,va-C*vb,vb,cost,R,not ex)
    U,first=T.top(R); return U,edge and down<0,first
# ---- the tail b >= Z where the density falls like e^-z: (a, eps), eps = e^-b ----------------------------------------------
def tail1(s,box,largest):
    """The logistic law, or (largest) the mirror image of the smallest-value one. psi = -a y - phi(x), x = eps e^(-a y): phi = 2 log(1+x), or x.
    Returns the ceiling, whether L falls with eps all over a box that starts at eps=0, with a over one that starts at a=0, and the side."""
    a1,a2,e1,e2=(arb(v) for v in box); a,e=(a1+a2)/2,(e1+e2)/2; R=(a2-a1)/2,(e2-e1)/2; Ra,Re=R; b=-e.log(); t,M=s.t,s.M; T=Sum(); de=da=zero; law=flat=True; big=largest
    c0,c1=(zero,one) if big else (arb(2),arb(2))                     # |phi''| and |phi'|, |(x phi')'|
    s1,s2=(half,one/12) if big else (one,one)                        # S = x e^-s(x): |s'|, |s''|
    g1,g2=(one,zero) if big else (one,one)                           # -log G: x, or log(1+x)
    for (v,va,vb),(p,q,l,r,n,ex) in zip(s.at_tail(a,b) if big else s.at(a,b),s.rows):
        ve=-vb/e; y1=t[l] if l>=0 else zero; y2=t[r] if r<M else t[q] if q<M else one; u0=exp(-a1*y1); x0=e2*u0
        def dx(ra,re,y=y2): return u0*(re+e2*y*ra)
        def d2(ra,re,y=y2): return u0*(2*y*ra*re+e2*sq(y*ra))
        fy=lambda ra,re:ra+a2*c1*dx(ra,re)
        sup=lambda ra,re:c0*sq(dx(ra,re))+c1*d2(ra,re)               # |psi''|
        end=lambda k1,k2:(lambda ra,re:k2*sq(dx(ra,re))+k1*d2(ra,re))
        S2,G2=end(s1,s2),end(g1,g2); ue=lambda k1,k2:u0*(k2*dx(Ra,Re)+k1*y2*Ra); ua=lambda k1,k2:y2*(k2*x0+k1)*dx(Ra,Re)     # (their changes in the slopes)
        inside=not (p==l or p<0) and not (q==r or q==M) or ex or (p>=0 and q<M)
        wr=zero if ex or not inside else t[q]-t[p]
        if l>=0 and r<M:
            w=t[r]-t[l]
            def Xy(ra,re): d,D=dx(ra,re),d2(ra,re); return a2*D+2*ra*d if big else 4*a2*x0*sq(d)+4*d*(a2*d+x0*ra)+2*a2*x0*D+2*(a2*D+2*ra*d)
            wr=zero if ex else t[q]-t[p]; cost=lambda ra,re:sq(wr*fy(ra,re))/4+(w*Xy(ra,re)).min(2*sup(ra,re)); f=fy(Ra,Re)
            de=de+n*(ve+w*(u0*(1+a2*y2)*Ra if big else 4*a2*u0*(x0+1)*dx(Ra,Re)+2*u0*Ra*(x0+a2*x0*y2+1+a2*y2))+w*a2*u0*c1*w*f/2)
            da=da+n*(va+w*(c1*dx(Ra,Re)*(1+a2*y2)+c1*y2*x0*Ra+(0 if big else 4*a2*y2*x0*dx(Ra,Re)))+w*(1+c1*a2*y2*x0)*w*f/2)
        else:
            parts=[]                                                 # the functions of one end that make up the share, besides log a, log eps
            if inside: flat=False
            if l>=0: parts.append((s1,s2))
            elif r<M: parts.append((g1,g2))
            if l<0 and (p>=0 or ex): law=False
            if not inside: parts.append((s1,s2) if p>=0 else (g1,g2))
            def cost(ra,re,parts=parts): return sum((k2*sq(dx(ra,re))+k1*d2(ra,re) for k1,k2 in parts),zero)+(sup(ra,re)+sq(wr*fy(ra,re))/4 if inside else 0)
            ch=sum((ue(*k) for k in parts),zero); ca=sum((ua(*k) for k in parts),zero)
            if inside: ch=ch+u0*(c0*dx(Ra,Re)+c1*y2*Ra)+wr*a2*u0*c1*wr*fy(Ra,Re)/4
            de=de+n*(ve+ch); da=da+n*(va+ca)
        T.add(n,v,va,ve,cost,R,not ex)
    U,first=T.top(R); return U,law and box[2]==0 and de<0,flat and box[0]==0 and da<0,first
# ---- the smallest-value law's upper tail b >= Z: (h, a), h = a e^b ----------------------------------------------------------
def tail2(s,box,Z):
    """psi = a y - h J(y), J = (e^(a y) - 1)/a. Returns the ceiling, whether L falls with a over a box that starts at a=0, whether it is under the
    flat law over one that starts at h=a=0, and the side."""
    h1,h2,a1,a2=(arb(v) for v in box); h,a=(h1+h2)/2,(a1+a2)/2; R=(h2-h1)/2,(a2-a1)/2; Rh,Ra=R; t,M=s.t,s.M; T=Sum(); b=(h/a).log(); fall=along=zero; law=flat=True; w0=arb(Z).exp().max(h1/a2); rows=[w for w in s.rows if w[2]>=0]; add=zero
    for p,q,l,r,n,ex in s.rows:
        if l>=0: continue
        if ex: law=False; add=add+n*(a2.log()+w0.log()-w0-(1-exp(-w0)).log())
        elif p>=0: law=False; add=add+n*(-w0-(1-exp(-w0)).log())
    for (v,va,vb),(p,q,l,r,n,ex) in zip(s.at_upper(h,a,rows) if rows else [],rows):
        vh,vk=vb/h,va-vb/a; y=t[r] if r<M else t[q] if q<M else t[p]; E=exp(a2*y); k=top(one,h2*y*E); wr=zero if ex or q==M else t[q]-t[p]; F=lambda rh,ra:ra*k+E*rh
        if q==M:                                                     # -h (J(p) - J(l))
            d=t[p]-t[l]; cost=lambda rh,ra:2*d*t[p]*exp(a2*t[p])*rh*ra; along=along-n*d; ch=None; fall=fall-n*h1*(t[p]**2-t[l]**2)/2
        elif r<M: d=t[r]-t[l]; cost=lambda rh,ra:sq(wr*F(rh,ra))/4+d*(2*y*E*ra*rh+h2*sq(y*ra)*E); ch=d*(y*E*Rh+h2*sq(y)*E*Ra)+d*d*k*F(Rh,Ra)/2; along=along+n*(vh+d*y*E*Ra+d*d*E*F(Rh,Ra)/2)
        else: flat=False; d=t[q]-t[l]; cost=lambda rh,ra:sq(wr*F(rh,ra))/4+2*d*y*E*rh*ra; ch=d*(y*E*Rh+h2*sq(y)*E*Ra)+sq(wr)*k*F(Rh,Ra)/4
        if ch is not None: fall=fall+n*(vk+ch)
        T.add(n,v,vh,vk,cost,R,not ex)
    U,first=T.top(R); return U+add,law and box[2]==0 and fall<0,law and flat and box[0]==0 and box[2]==0 and along+top(fall,zero)*exp(-arb(Z))<0,first
def at_tail(s,a,b):
    """at() for the mirror image of the smallest-value law: s holds the mirrored rows, z -> -z."""
    F=s.law; m=s.other; v=m.at(a,-a-b); return [(x,xa-xb,-xb) for x,xa,xb in v]      # (b' = -a - b)
def at_upper(s,h,a,rows):
    return s.at(a,(h/a).log(),rows)
Data.at_tail=at_tail; Data.at_upper=at_upper
# ---- beyond a = A ------------------------------------------------------------------------------------------------------------
def cell(s,A,j,m1,m2,octave,losses=False):
    """a >= A (or up to 2A), the mode in [m1, m2] (None: infinite), between the ages j-1 and j. A ceiling, or None.
    losses: only bounds whose fall with a is known, for rows that have to outweigh others that rise."""
    A=arb(A); A2=2*A if octave else A; best=grow=sinks=zero; t,M,F=s.t,s.M,s.law; left=0; push=zero
    for p,q,l,r,n,ex in s.rows:
        for up in(True,False):
            if not (q<j if up else p>=j): continue                    # the row lies below the mode (up), or above it
            near,far=(m1,m2) if up else (m2,m1); T=(lambda x:x) if up else (lambda x:-x); x=t[q] if up else t[p]; end=r if up else l; free=end==(M if up else -1); other=l if up else r
            de=T(near-x); room=None if free else T(t[end]-x); cum=F.G if up else F.S; z=lambda y:A*(y-near)
            if end==(q if up else p):
                if not ex: continue                                    # nothing is lost on this side
                d=None if other==(-1 if up else M) else T(x-t[other])  # the density rises towards the mode and is cut off at x
                lam=F.lamG if up else F.lamS; g=A2.log()-((1-exp(-lam*A*d)).log() if d is not None else 0); grow=grow+n
                if not up and not F.sym:                                # ... and with e^z there, for the smallest-value law
                    dd=de if far is None else T(far-x); g=g+A2*dd; grow=grow+n*A*dd; left+=n if far is None else 0
                best=best+n*g; continue
            D=de if free else de.min(room); D=low(D); val=[]
            if D>0:
                cut=near if free or T(near-t[end])<0 else t[end]; zx=z(x); loss=F.loss(up,z(cut),zx)
                if ex: rise=F.rise(up,zx,A*D/2); val.append(((2/D).log()-rise,rise))
                else: val.append((-loss,loss))
                if not losses:                                         # the stretch from the mode on, at A and the near end: it holds for all a >= A
                    y=p if up else q; rest=1-exp(-loss)
                    if ex: val.append((A.log()+(zx-loss if not F.sym and not up else F.lg(zx)-(F.G(z(cut)) if up else F.S(z(cut))).log())-rest.log(),None))
                    else:
                        far_=exp(-F.loss(up,z(cut),z(t[y]))) if 0<=y<M else zero; kept=exp(-loss)-far_; val.append(((kept/(1-far_)).log(),None))
            if ex: val.append((F.K.log()+(top(A2.log(),-room.log()) if room is not None else A2.log()),"rises"))
            if not val: continue
            v=min(val,key=lambda v:(float(v[0]) if float(v[0])==float(v[0]) else INF)); best=best+n*v[0]
            if v[1]=="rises": grow=grow+n
            elif v[1] is not None: sinks=sinks+n*v[1]; push=push+(n*v[1] if not up else 0)
    if left and not push>=left: return None                            # out to m = -inf: it falls as the mode goes
    if not octave and not grow<=sinks: return None if losses or not grow>0 else cell(s,A,j,m1,m2,octave,True)
    if left and not losses: u=cell(s,A,j,m1,m2,octave,True); return u
    return best
def modes(s,skip=None):
    """Cells that cover every place of the mode: (j, m1, m2). skip=(m1, m2, i): left out, next to the age i."""
    t,M=s.t,s.M; todo=[(0,None,arb(-4)),(0,arb(-4),arb(-1)),(0,arb(-1),t[0])]+[(j,t[j-1],t[j]) for j in range(1,M)]+[(M,t[M-1],arb(2)),(M,arb(2),arb(5)),(M,arb(5),None)]
    if skip: x,y,i=skip; assert (not i or t[i-1]<x) and (i+1==M or y<t[i+1]); todo=[c for c in todo if c[0] not in(i,i+1)]+[(i,t[i-1] if i else None,x),(i+1,y,t[i+1] if i+1<M else None)]
    return todo
def halved(c):
    j,m1,m2=c; m=arb(float(2*m2-1 if m1 is None else 2*m1 if m2 is None else (m1+m2)/2)); return [(j,m1,m),(j,m,m2)]
def steep(s,A,thr,octave,skip=None):
    """Every cell of the mode under thr?"""
    todo=modes(s,skip); k=0
    while todo:
        c=todo.pop(); u=cell(s,A,*c,octave); k+=1; m1,m2=c[1:]
        if u is not None and u<thr: continue
        if k>3000 or m1 is not None and m2 is not None and float(m2-m1)<1e-7 or m1 is None and float(m2)<-1e4 or m2 is None and float(m1)>1e4: return False
        todo+=halved(c)
    return True
def left(s,A,thr,skip=None):
    """The places of the mode, in stretches, that cells do not settle for A <= a <= 2A: only there are boxes needed."""
    todo=modes(s,skip); out=[skip[:2]] if skip else []
    while todo:
        c=todo.pop(); u=cell(s,A,*c,True); m1,m2=c[1:]
        if u is not None and u<thr: continue
        if m1 is not None and m2 is not None and float(m2-m1)<.25/A or m1 is None and float(m2)<-100 or m2 is None and float(m1)>100: out.append((m1,m2))
        else: todo+=halved(c)
    return out
def before(s,A,Z,thr):
    """A <= a <= 2A and b >= Z, so that the mode -b/a is before every age: under thr?"""
    todo=[(None,-arb(Z)/(2*arb(A)))]; k=0
    while todo:
        m1,m2=todo.pop(); u=cell(s,A,0,m1,m2,True); k+=1
        if u is not None and u<thr: continue
        if k>200: return False
        m=arb(float(2*m2-1 if m1 is None else (m1+m2)/2)); todo+=[(m1,m),(m,m2)]
    return True
def far_tail(s,A,H,Z):
    """The smallest-value law, b >= Z, a <= A, h >= H."""
    A,H=arb(A),arb(H); t,M=s.t,s.M; u=E=own=zero; N=0; w0=arb(Z).exp().max(H/A); e=exp(-arb(Z)); am=A.min(H*e); G=(1-exp(-w0)).log()
    for p,q,l,r,n,ex in s.rows:
        if l<0:
            if ex: u=u+n*(A.log()+w0.log()-w0-G)
            elif p>=0: u=u+n*(-w0-G)
        elif p>l:
            D=t[p]-t[l]; E=E+n*D
            if not ex: u=u-n*H*D
            else:
                if not H*D>=2: return None
                u=u+n*(H.log()-H*D-(1-exp(-H*D)).log()); N+=n
        elif ex: u=u+n*(H.log()+am*t[p]-((1-exp(-H*(t[r]-t[l]))).log() if r<M else 0)); N+=n; own=own+n*t[p]
    return u if N/H+(zero if H*e>=A else own*e)<=E else None
# ---- ranges that only touch ----------------------------------------------------------------------------------------------------
def around(x,y): return x.union(y)
class Touch(base.Touch):
    def __init__(o,s,c):
        super().__init__(s,c); o.F=s.law; o.mid=float(s.law.quant(o.u,o.v)) if o.u and o.v else 0.; M=s.M
        # section 8: windows that agree on one side. (terms, products, the age l* or r*)
        E=[w for w in s.rows if w[1]==c<w[3]]; T=[w for w in s.rows if w[0]==c>w[2]]; o.sides=[]; o.pairs=[]
        def pairs(w,skip=None):
            """The second order: half of each range's (lost/its mass)^2 as a loss, of its window's as a gain."""
            p,q,l,r,n,ex=w; far=lambda lo,hi:[k for k in ([("L",lo)] if 0<=lo<c else [])+([("R",hi)] if c<hi<M else []) if k[0]!=skip]; kind=lambda lo,hi:"S" if lo==c else "G" if hi==c else "1"
            return [((j,k),-n,kind(p,q),False) for j in far(p,q) for k in far(p,q)]+[((j,k),n,kind(l,r),kind(l,r)!=kind(p,q)) for j in far(l,r) for k in far(l,r)]
        for w in s.rows:
            if not(w[2]>c or w[3]<c): o.pairs+=pairs(w)
        for side,i in(("L",2),("R",3)):
            if not E or not T or max(w[i] for w in T)>min(w[i] for w in E): continue
            terms={}; square=[]
            for w in s.rows:
                if not(w[2]>c or w[3]<c): square+=pairs(w,side if w in E or w in T else None)
            for w in s.rows:
                p,q,l,r,n,ex=w
                if l>c or r<c: continue
                far=lambda lo,hi:([("L",lo)] if 0<=lo<c else [])+([("R",hi)] if c<hi<M else []); touches=w in E or w in T
                for lo,hi,g in((p,q,n),(l,r,-n)):
                    kind="S" if lo==c else "G" if hi==c else "1"
                    for k in far(lo,hi):
                        if not(touches and k[0]==side): terms.setdefault(k,[]).append((g,kind,touches))
            o.sides.append((side,terms,square,max(w[i] for w in T)))
    def T(o,s): return o.u*o.F.G(s).log()+o.v*o.F.S(s).log()
    def most(o,s1,s2): p=arb(o.u)/(o.u+o.v); return o.T(s2) if o.F.G(s2)<p else o.T(s1) if o.F.G(s1)>p else o.B
    def e(o,k,s,a): d=o.dist(k[1]); return o.F.G(s-a*d) if k[0]=="L" else o.F.S(s+a*d)
    def over(o,a,s1,s2):
        U=o.most(s1,s2)
        for f,n in o.open:
            y=sum((o.e(k,s2 if k[0]=="L" else s1,a) for k in f),zero)
            if not y<=half: return None
            U=U+n*(y+sq(y))
        return U
    def gap(o,plus,minus):
        """Is the sum of the stretches in plus at least that in minus, exactly? A stretch: two places of ages."""
        k={}
        for S,g in((plus,1),(minus,-1)):
            for i,j in S: i,j=min(i,j),max(i,j); k[j]=k.get(j,0)+g; k[i]=k.get(i,0)-g
        x=[(Fraction(o.s.ages[i]),m) for i,m in k.items() if m]
        if not o.s.log: return sum(v*m for v,m in x)>=0
        v=Fraction(1)
        for y,m in x: v*=y**m
        return v>=1
    def under(o,a,s1,s2):
        """under_, with the ends of both sides, or without those of one on which the windows agree: L <= B + the other side's gains, less losses."""
        if o.under_(a,s1,s2,{k:[(n,i,False) for n,i in v] for k,v in o.terms.items()},o.pairs,one,True): return True
        for side,terms,square,i in o.sides:
            y=zero if not 0<=i<o.s.M else top(*[o.e((side,i),s,a) for s in(s1,s2)])
            if y<half and o.under_(a,s1,s2,terms,square,1/(1-y),False): return True
        return False
    def under_(o,a,s1,s2,terms,square,more,both):
        """L < B for every a' >= a and s in [s1, s2]? Below, an end's term e is at most e^-(a d -+ s) (the double-exponential one: at most its value at
        a, falling faster still), and the loss it is held against at least a fraction f of e^-(a D -+ s). So their ratio is at most its value at a if
        the gains' distances add up to D or more."""
        F=o.F; S=(s1,s2); share=arb(o.u)/(o.u+o.v); m=top(abs(s1),abs(s2)); W=low(F.G(s1),F.S(s2))
        if not a*o.d-m>=1 or not (F.G(m-a*o.d)+F.S(a*o.d-m))/W<=half: return False
        at=o.most(s1,s2) if both else o.B; box=around(s1,s2); w={"1":one,"G":1/F.G(box),"S":1/F.S(box)}; N={}
        w={k:(low(v),top(v)) for k,v in w.items()}
        for k,v in terms.items():                                      # losses less gains; a window that touches gains `more` times its own
            tot={}
            for n,i,own in v: j=(i,own and n<0); tot[j]=tot.get(j,0)+n
            if any(tot.values()): N[k]=sum((n*w[i][0 if n>0 else 1]*(more if own else 1) for (i,own),n in tot.items() if n),zero)
        hi=lambda k:top(*[o.e(k,s,a) for s in S]); gains=[((k,),-v) for k,v in N.items() if not v>=0]
        # -log(1-x) <= x + x^2/(2(1-x)) for a touching window; for the others (1-x')/(1-x) is at most what its first two orders say, x' >= x
        gm_=1/(1-(F.G(m-a*o.d)+F.S(a*o.d-m))/W); two={}
        for ks,n,i,own in square:
            c_=arb(n)/2; j=tuple(sorted(ks)); x=two.setdefault(j,[zero,zero]); x[0]=x[0]+c_*sq(w[i][1] if n>0 else w[i][0])*(sq(more)*gm_ if own else 1)
        extra={}
        def size(ks,g):
            x=abs(g)
            for j in ks: x=x*hi(j)
            return x
        if at<o.B and sum((size(*x) for x in gains),zero)+sum((size(j,x[0]) for j,x in two.items() if not x[0]<=0),zero)<o.B-at: return True
        if both and F.G(s1)<share and F.G(s2)>share:
            c2=low(o.u*F.gG(box)+o.v*F.gS(box))/2; at0={"1":Fraction(1),"G":Fraction(o.u+o.v,o.u),"S":Fraction(o.u+o.v,o.v)}; gm=top(F.g(box))
            nil=[k for k,v in o.terms.items() if k in N and sum(n*at0[i] for n,i in v)==0]; new=[]
            if nil and not c2>0: return False
            for ks,g in gains:
                if len(ks)==1 and ks[0] in nil: c1=sum((abs(n)*gm*sq(w[i][1]) for n,i in o.terms[ks[0]] if i!="1"),zero); extra[ks*2]=sq(c1)*len(nil)/(4*c2)
                else: new.append((ks,g))
            gains=new
        for j,x in two.items():
            g=x[0]+extra.pop(j,zero)
            if not g<=0: gains.append((j,g))
        gains+=list(extra.items())
        sgn=lambda k:-1 if k[0]=="L" else 1; double=lambda k:k[0]=="R" and not F.sym
        # at a' >= a: e(L) >= f e^(s - a' d), f = its fraction at a; the same for S in the logistic law
        refs=[]
        for k,v in N.items():
            if v>0:
                if double(k): refs.append((v*low(*[o.e(k,s,a) for s in S]),[],k))
                else: refs.append((v*low(*[o.e(k,s,a) for s in S]),[(o.c,k[1])],k))
        for side,l,q,r,n in o.beyond:
            if side=="R" and not F.sym: continue
            if not (o.dist(l)*a-m>=0): continue
            f=(lambda i,s:F.G(s-a*o.dist(i))) if side=="L" else (lambda i,s:F.S(s+a*o.dist(i))); rho=top(*[f(r,s)/f(q,s) for s in S]) if 0<=r<o.s.M else zero
            refs.append((n*exp(-a*(o.dist(q)-o.dist(l)))*(1-rho),[(l,q)],None))     # G(q)/G(l) >= e^-(a (q-l)): (1-e^-w)/w and 1/(1+e^z) fall
        for v,D,k in refs:
            tot=zero
            for ks,g in gains:
                if k and double(k): ok=any(double(j) and o.farther(j[1],k[1]) for j in ks)            # e^-(e^z): the farther end falls faster, at every s
                else:
                    plain=[(o.c,j[1]) for j in ks if not double(j)]; ok=o.gap(plain,D) or any(double(j) and o.dist(j[1])*exp(low(s1)+a*o.dist(j[1]))>=sum((o.dist(y) for _,y in D),zero) if k else False for j in ks)
                if not ok: tot=None; break
                x=abs(g)                                               # the most of each factor at a: e^(+-s - a d) for the plain ones
                for j in ks: x=x*(top(*[exp(-sgn(j)*s-a*o.dist(j[1])) for s in S]) if not double(j) else hi(j))
                tot=tot+x
            if tot is not None and tot<v: return True
        return False
    def reach(o,a):
        w=arb(1)/64; m=arb(round(o.mid*64))/64; out=[]
        if not o.under(a,m-w,m+w): return None
        for sg in(-1,1):
            k=1
            while k<100 and o.under(a,*((m+k*w,m+(k+1)*w) if sg>0 else (m-(k+1)*w,m-k*w))): k+=1
            out.append(m+sg*k*w)
        return out
    def ends(o,A,near):
        """For a >= A, the mode within d/2 of c, and s outside near (None: anywhere): what a window lacks is at most G(-A d/2) + S(A d/2) of 1, or of
        G(A d/2) (S(-A d/2)) if it ends at c."""
        F=o.F; z=A*o.d/2; e=F.G(-z)+F.S(z); share=arb(o.u)/(o.u+o.v)
        if near and not (F.G(near[0])<share and F.G(near[1])>share): near=None
        return (top(o.T(near[0]),o.T(near[1])) if near else o.B)-(o.u+o.v)*(1-e/low(F.G(z),F.S(-z))).log()
    def above(o):
        """A member above B, far out: at s*, or one Newton step from it."""
        try:
            for k in(4,8,16,32,64,128):
                ctx.prec=PREC+6*k; D=o.s.again(); t=Touch(D,o.c); F=o.F; a=arb(float(k/float(o.d))); s=F.quant(o.u,o.v).mid(); c=o.u*F.gG(s)+o.v*F.gS(s)
                for _ in(0,1):
                    b=(s-a*D.t[o.c]).mid(); v=D.at(a,b)
                    if total(v,D.rows)>t.B: return float(a),float(b),k
                    s=(s+total(v,D.rows,2)/c).mid()
        finally: ctx.prec=PREC
# ---- a flat law with no slope ----------------------------------------------------------------------------------------------------
def exactly(s,k):
    """The sum of k[i] times the age i on the scale of t: 0 exactly, or a ball. (The k add up to 0.)"""
    k={i:m for i,m in k.items() if m}
    if not k: return 0
    if s.log:
        if max(map(abs,k.values()))<200:
            v=Fraction(1)
            for i,m in k.items(): v*=Fraction(s.ages[i])**m
            if v==1: return 0
    elif sum(Fraction(s.ages[i])*m for i,m in k.items())==0: return 0
    return sum((s.t[i]*m for i,m in k.items()),zero)
def spread(w,rate,bend_):
    """A lower and an upper bound of the variance of y on a stretch w under a density whose log has a slope of at most `rate` and a second
    derivative between -bend_ and 0: within e^(+-bend_ w^2/8) of an exponential one's, which is w^2 (1/12 - (rate w)^2/240 + ...)."""
    x=rate*w; b=exp(bend_*sq(w)/8)
    return (sq(w)*(one/12-sq(x)/240)/b if x<=1 else zero),sq(w)/12*b
class Flat:
    """L near a = 0 is the flat law's plus a S1(b) + a^2 S2(b) at most. k1 = c1 - (what running units lose), k2 = c1 + (what units found failed
    lose), c1 = sum n (mean of the window - mean of the range)."""
    def __init__(f,s):
        t,M=s.t,s.M; f.s=s; f.closed=[w for w in s.rows if w[2]>=0 and w[3]<M]; c={}; run={}; dn={}
        def put(d,*x):
            for i,m in x: d[i]=d.get(i,0)+m
        for p,q,l,r,n,e in s.rows:
            if l>=0 and r<M: put(c,(l,n),(r,n),(p,-n),(q,-n))
            elif l>=0 and q==M: put(run,(p,2*n),(l,-2*n))
            elif r<M and p<0: put(dn,(r,2*n),(q,-2*n))
        half_=lambda v:v if isinstance(v,int) else v/2
        f.k1=half_(exactly(s,{i:c.get(i,0)-run.get(i,0) for i in {*c,*run}})); f.k2=half_(exactly(s,{i:c.get(i,0)+dn.get(i,0) for i in {*c,*dn}})); f.c1=sum((m*t[i] for i,m in c.items()),zero)/2; f.dn=sum((m*t[i] for i,m in dn.items()),zero)/2; f.has_dn=bool(dn)
        both=[w for w in s.rows if w[2]<0 and w[3]==M]; f.u,f.v=sum(w[4] for w in both if w[1]<M),sum(w[4] for w in both if w[0]>=0); f.pp=sum((w[4]*t[w[0]] for w in both if w[0]>=0),zero); f.qq=sum((w[4]*t[w[1]] for w in both if w[1]<M),zero)
    def column(f,a0,upto=None,m=128,Zc=5):
        """0 < a <= a0 and every b (up to `upto`, if given): under the flat law all over?"""
        F=f.s.law; A=arb(a0); t=f.s.t; hi=arb(Zc) if upto is None else arb(upto)+A; w=(hi+Zc)/m; share=arb(f.u)/(f.u+f.v) if f.u+f.v else None
        T=lambda b:(f.u*F.G(b).log() if f.u else 0)+(f.v*F.S(b).log() if f.v else 0); B=shares(f.u,f.v); cells=[(None,arb(-Zc))]+[(-Zc+i*w,-Zc+(i+1)*w) for i in range(m)]+([(hi,None)] if upto is None else [])
        for b1,b2 in cells:
            z2=None if b2 is None else b2+A; r1=one if b1 is None else F.rho(b1); r2=-one if z2 is None else F.rho(z2)
            if F.sym: kh=half if b1 is not None and z2 is not None and not (b1>0 or z2<0) else F.kap(b1) if z2 is None or b1 is not None and b1>0 else F.kap(z2); kl=zero if b1 is None or z2 is None else low(F.kap(b1),F.kap(z2))
            else: kh=F.kap(z2); kl=zero if b1 is None else F.kap(b1)
            s1,s2=r2-kh*A,r1; mx=top(abs(s1),abs(s2)); mn=low(abs(s1),abs(s2)) if s1>0 or s2<0 else zero; d=A*top(abs(r1),abs(r2)); S2=f.dn*F.dG.min(kh/2)              # (-(log G)'' <= kappa/2 in both laws)
            for p,q,l,r,n,e in f.closed:
                wr,ww=(zero if e else t[q]-t[p]),t[r]-t[l]; Mw=(sq(t[l])+t[l]*t[r]+sq(t[r]))/3; Mr=(sq(t[p])+t[p]*t[q]+sq(t[q]))/3; S2=S2+n*(sq(mx)*spread(wr,d,kh*sq(A))[1]-sq(mn)*spread(ww,d,kh*sq(A))[0]+kh*exp(d*ww)*Mw-kl*exp(-d*wr)*Mr)/2
            G1,S_2=(zero if b1 is None else F.G(b1)),(zero if b2 is None else F.S(b2)); two=f.u+f.v
            if F.sym: S1=(top(f.k1*G1,f.k1*(one if b2 is None else F.G(b2))) if not isinstance(f.k1,int) else zero)+(top(-f.k2*S_2,-f.k2*(one if b1 is None else F.S(b1))) if not isinstance(f.k2,int) else zero)
            else: w1,w2=(zero if b1 is None else exp(b1)),exp(b2); k=f.k1+f.dn/2 if f.has_dn else f.k1; S1=(top(k*w1,k*w2) if not isinstance(k,int) else zero)-f.k2
            if two:
                if b1 is None: hG1=one; hS1=zero
                else: hG1,hS1=F.hG(b1),F.hS(b1)
                S1=S1+f.qq*hG1-f.pp*hS1
            room=zero if share is None else B-T(b2) if b2 is not None and F.G(b2)<share else B-T(b1) if b1 is not None and F.G(b1)>share else zero
            if not (S1<=0 and S2<0 or S1<0 and S1+A*S2<0 or A*top(S1,zero)+sq(A)*top(S2,zero)<room): return False
        return True
    def corner(f,h0,Z):
        """The smallest-value law, b >= Z, 0 < h <= h0, a <= h e^-Z."""
        if not (isinstance(f.k1,int) or f.k1<0): return False
        F,t=f.s.law,f.s.t; z=arb(Z)
        if f.v and not f.v*(F.S(z)/F.G(z)).log()<shares(f.u,f.v): return False
        h0=arb(h0); e=exp(-z)
        for i in range(8):                                               # a/h in [e i/8, e (i+1)/8]
            r1,r2=e*i/8,e*(i+1)/8; a0=h0*r2; E=exp(a0); hi,lo=E*(1+a0)-r1,1-r2; u=C=zero; N=0
            for p,q,l,r,n,ex in f.closed:
                wr,ww=(zero if ex else t[q]-t[p]),t[r]-t[l]; Mw,Mr=(sq(t[l])+t[l]*t[r]+sq(t[r]))/3,(sq(t[p])+t[p]*t[q]+sq(t[q]))/3; N+=n; c=h0*a0*E
                u=u+n*(sq(hi)*spread(wr,h0*hi,c)[1]-sq(lo)*spread(ww,h0*hi,c)[0]); C=C+n*(E*exp(h0*hi*ww)*Mw-exp(-h0*hi*wr)*Mr)
            if not u+(zero if h0*C<=2*f.c1 else r2*C.max(zero))+h0*sq(r2)*E*N/3<0: return False
        return True
def law_top(D,rate):
    """The highest log-likelihood of the exponential laws e^(-h y), h > 0: concave in h, so the slopes at two rates bound it. None if some row has
    no chance under them."""
    rows=[w for w in D.rows if w[2]>=0]
    if any(w[2]<0 and (w[5] or w[0]>=0) for w in D.rows): return None
    if not rows: return zero
    def at(h): v=D.edge(h,rows); return total(v,rows),total(v,rows,1)
    if rate:
        h1,h2=arb(rate)*(1-2.**-20),arb(rate)*(1+2.**-20); (L1,d1),(_,d2)=at(h1),at(h2)
        if d1>0 and d2<0: return top(L1+d1*(h2-h1))
    h=arb(2.**-30); L,d=at(h)
    if d<0: return top(L-d*h)
    raise Open("the best exponential law")
def start(P,tries=3):
    """A good member to start from: the best humps of a grid, climbed. It proves nothing."""
    from scipy.optimize import minimize
    A=np.repeat(np.geomspace(.02,300,30)[:,None],27,1); o=np.array([.7,1.5,3,6,12,25.]); B=np.concatenate([o[::-1]*np.ones((30,1)),-A[:,:15]*np.linspace(0,1,15),-A[:,:6]-o],1); V=P.L(A,B); p=np.pad(V,1,constant_values=-INF); hump=np.isfinite(V)
    for i in(-1,0,1):
        for j in(-1,0,1):
            if i or j: hump&=V>=np.roll(p,(i,j),(0,1))[1:-1,1:-1]
    hump&=(A>1e-9)&(A<1e9); best=(-INF,None)
    for v,a,b in sorted(zip(V[hump],A[hump],B[hump]),reverse=True)[:tries]:
        t=max(1.,.1*abs(b)); f=lambda u:-float(P.L(np.array(a*np.exp(u[0])),np.array(b+t*u[1]))); x=np.zeros(2)
        for _ in range(2): x=minimize(f,x,method="Nelder-Mead",options=dict(maxfev=400,xatol=1e-10,fatol=1e-12)).x
        at=(float(a*np.exp(x[0])),float(b+t*x[1])); v=float(P.L(*map(np.array,at)))
        if v>best[0] and 1e-9<at[0]<1e9: best=(v,at)
    return best
# ---- the whole half-plane ----------------------------------------------------------------------------------------------------------
def certify(family,x,c,n,tl,tr,tol=1e-6,budget=60_000,at=None):
    t0=time.perf_counter(); args=(family,x,c,n,tl,tr); s=Data(*args); info={}
    if s.none: return "no information",None,info
    P=problem(*args); m=s.mirrored()
    s.again=lambda:Data(*args); m.again=lambda:Data(*args).mirrored(); off=s.off
    if s.lev: s,m,P=m,s,P.mirrored()                                      # GumbelLEV: the mirror image is a Gumbel
    s.other,m.other=m,s; F=s.law; M=s.M; t=s.t
    late=[w[0] for w in s.rows if w[0]>w[2]]; early=[w[1] for w in s.rows if w[1]<w[3]]; lo,hi=max(late,default=-1),min(early,default=M); exact=any(w[5] for w in s.rows)
    if lo<=hi and exact: return "no limit",None,info
    if lo<hi: return "none",zero,info
    s.ownends=m.ownends=any(w[5] and (w[0]==w[2] or w[1]==w[3]) for w in s.rows)
    if not F.sym and any(w[5] and w[0]==w[2]>lo for w in s.rows):          # a failure at its window's start: its density outgrows what the others lose?
        k={}
        for p,q,l,r,nn,ex in s.rows:
            if ex and p==l and p>lo: k[p]=k.get(p,0)+nn; k[lo]=k.get(lo,0)-nn
            if q<r and q<lo: e=min(lo,r); k[e]=k.get(e,0)-nn; k[q]=k.get(q,0)+nn
        v=exactly(s,k)
        if isinstance(v,int) or v>0: return "no limit",None,dict(info,outgrows=True)
    touch=Touch(s,lo) if lo==hi else None
    if touch and touch.common() is not None: return ("none" if touch.common() else "highest"),touch.B,dict(info,common=True)
    laws=[]; f=Flat(s); fm=Flat(m)
    if touch: laws.append(("one age",touch.B))
    if all((w[2]>=0 and w[3]<M) or not (w[5] or w[0]>=0 and w[1]<M) for w in s.rows): laws.append(("flat",sum((w[4]*((one if w[5] else t[w[1]]-t[w[0]])/(t[w[3]]-t[w[2]])).log() for w in f.closed),zero)+shares(f.u,f.v)))
    rates={}
    for v,kind,h in limits(P):
        D=s if kind=="falls" else m
        if h and not any(w[2]<0 and (w[5] or w[0]>=0) for w in D.rows): r=[w for w in D.rows if w[2]>=0]; rates[kind]=h; laws.append((kind,total(D.edge(arb(h),r),r)))
    law,B=max(laws,key=lambda v:float(v[1]),default=("",None)); info["law"]=law
    try:
        if B is not None and counted(s,("one age",touch.u,touch.v) if law=="one age" else (law,s if law=="falls" else m,arb(rates.get(law,0.)))): return "none",B,dict(info,counted=True)
        if at is None: at=start(P)[1]
        reached=touch.above() if touch and law=="one age" else None
        best=low(s.L(*(arb(v) for v in at))) if at else None
        if best is not None and not best.is_finite(): best=None
        if best is not None and (B is None or best>B+1e-9): strict,reached,thr=False,None,best+tol
        elif reached: strict,best,thr=False,B,low(B)+tol; info["reached"]=reached
        elif B is not None: strict,thr,best=True,low(B),None
        else: raise Open("nothing to start from")
        ZU=F.ZU if F.sym or not any(w[2]<0 for w in s.rows) else 3.25; ZL=F.ZL; near=[]
        if touch and strict and law=="one age":
            for k in(2,3,4,5,6,8,10,13,17,22,30):
                a=arb(float(k/float(touch.d))); r=touch.reach(a)
                if r: near.append((a,r))
        def ends(A):
            if not touch: return True
            r=[v for a,v in near if a<=A]; return (r or not near and not (strict and law=="one age")) and touch.ends(arb(A),r[-1] if r else None)<thr
        d=touch.d/2 if touch else None; skip=(t[lo]-d,t[lo]+d,lo) if touch else None; A=8.
        while not (ends(A) and steep(s,A,thr,False,skip)):
            A*=2
            if A>1e6: raise Open("steep")
        while A>8 and ends(A/2) and steep(s,A/2,thr,True,skip): A/=2
        info["A"]=A; count=dict(P=0,S=0,T1=0,T2=0); info["count"]=count; flat=0.
        if strict and law=="flat": flat=next((v for v,m in((.25,96),(.125,128),(.0625,128),(.03125,192),(.015625,256),(.0078125,256),(.00390625,256)) if f.column(v,None if F.sym else ZU,m)),0.); info["flat"]=flat
        def sweep(ch,todo,test):
            while todo:
                b=todo.pop(); count[ch]+=1
                if sum(count.values())>budget: raise Open("budget in chart "+ch)
                ok,first=test(b)
                if ok: continue
                x1,x2,y1,y2=b
                if first is None: first=(x2-x1)*max(1.,abs(y1),abs(y2))>(y2-y1)*max(1.,x2)   # (out of digits: the longer side)
                if first: v=(x1+x2)/2; todo+=[(x1,v,y1,y2),(v,x2,y1,y2)]
                else: v=(y1+y2)/2; todo+=[(x1,x2,y1,v),(x1,x2,v,y2)]
        As=1. if touch else 8.; cS=float(t[lo]) if touch else (min(1.,max(0.,float(-at[1]/at[0]))) if at else .5)
        def boxes(a1,a2,c):
            g=np.linspace(-ZL-a2*(1-c)-1e-9,ZU+a2*c+1e-9,max(3,int(np.ceil((ZL+ZU+a2)/max(1.,min(a2/2,4))))+1)); return [(a1,a2,float(u),float(v)) for u,v in zip(g[:-1],g[1:])]
        def out(b,C): a1,a2,b1,b2=(arb(v) for v in b); return b1-C*a1>=ZU and b1-C*a2>=ZU or b2+a1*(1-C)<=-ZL and b2+a2*(1-C)<=-ZL
        def inP(b):
            if out(b,zero): return True,0
            u,down,first=plane(s,b,0.,strict); return u<thr or strict and down,first
        def inS(b,open_):
            C=arb(cS)
            if out(b,C): return True,0
            a1,a2,b1,b2=(arb(v) for v in b); x=[C-v/w for v in(b1,b2) for w in(a1,a2)]; x,y=low(*x),top(*x)
            if all(m1 is not None and y<m1 or m2 is not None and x>m2 for m1,m2 in open_): return True,0
            if touch:
                e=(t[lo]-C)*a2; s1,s2=low(b1-abs(e)),top(b2+abs(e)); u=touch.over(a1,s1,s2)
                if u is not None and u<thr or any(a1>=a and s1>=r[0] and s2<=r[1] for a,r in near): return True,0
            u,_,first=plane(s,b,cS); return bool(u<thr),first
        ga=sorted({0.,*(2.**-k for k in(4,3,2,1,0)),2.,4.,8.,flat}); ga=[v for v in ga if v<=As]; todo=[]
        for a1,a2 in zip(ga[:-1],ga[1:]):
            if a2>flat: todo+=boxes(a1,a2,0.)
        sweep("P",todo,inP); a=As
        while a<A:
            open_=left(s,a,thr,skip); a*=2
            if open_: sweep("S",boxes(a/2,a,cS),lambda b:inS(b,open_))
        ga=[flat]+[v for v in(.25,.5,1.,2.,4.,8.) if v>flat]
        while ga[-1]<A: ga.append(2*ga[-1])
        for D,Z_ in ((s,ZU),(m,ZL)) if F.sym else ((m,ZL),):
            e2=float(np.exp(-Z_))*(1+1e-12); kind="falls" if D is s else "rises"
            def inT(b): u,falls,down,first=tail1(D,b,not F.sym); return u<thr or strict and (falls or down),first
            sweep("T1",[(x,y,0.,e2) for x,y in zip(ga[:-1],ga[1:])],inT)
        if not F.sym:
            H=16.; a=A; A=8.
            for k in range(20):                                          # the last octaves by the mode's place, where that will do
                if a>8. and before(s,a/2,ZU,thr): a/=2
                else: A=a; break
            while True:
                u=far_tail(s,A,H,ZU)
                if u is not None and u<thr: break
                H*=2
                if H>1e6: raise Open("far tail")
            h0=next((v for v in(1.,.5,.25,.125,.0625,.015625) if f.corner(v,ZU)),0.) if strict and law=="flat" else 0.
            e=[h0]; v=2.**-6; ez=float(np.exp(-ZU))*(1+1e-12)
            while v<H:
                if v>h0: e.append(v)
                v*=2
            e.append(H)
            def inU(b):
                h1,h2,a1,a2=(arb(v) for v in b)
                if h2*exp(-arb(ZU))<=a1: return True,0
                u,falls,corner,first=tail2(s,b,ZU); return u<thr or strict and (falls or corner),first
            sweep("T2",[(x,y,0.,min(y*ez,A)) for x,y in zip(e[:-1],e[1:])],inU)
        if not strict:                                                   # every limit law is under the best member
            for D,kind in((s,"falls"),(m,"rises")):
                u=law_top(D,rates.get(kind))
                if u is not None and not u<best and not reached: raise Open("a law as high as the best member")
            if any(not v<best for k,v in laws if not (reached and k=="one age")): raise Open("a law as high as the best member")
    except Open as e: info["t"]=time.perf_counter()-t0; return "open: "+str(e),None,info
    info["t"]=time.perf_counter()-t0; return ("none" if strict else "highest"),(B if strict else best)+off,info
