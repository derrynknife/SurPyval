"""The Normal and the LogNormal, whole, in ball arithmetic (python-flint): a certificate for what normal.py finds.

normal.md has the argument, by section. Nothing of normal.py's bounds is used here: it gives hints only (the best member, how far out to go,
the rate of the best exponential law), and a wrong hint can only make this fail. Every number is a ball that holds the exact one, from the
data on, and x < y is True only if it holds for all of both balls. A box is halved at a number both halves share, so the halves cover it.

certify(family, x, c, n, tl, tr) -> (verdict, value, information). Verdicts: 'highest', 'none', 'no limit', 'open: ...'."""
import time
from fractions import Fraction
import numpy as np
from flint import arb, ctx
import normal
from ceiling import problem
from scipy.special import ndtri
PREC=220; ctx.prec=PREC
one,half,zero=arb(1),arb(1)/2,arb(0); INF=float("inf"); Z=6; EIGHT=arb(4)/5
def G_(z): return (-z*half.sqrt()).erfc()/2                         # the normal's distribution function; S(z)=G(-z)
def g_(z): return (-z*z/2).exp()/(2*arb.pi()).sqrt()
def hz(z): return g_(z)/G_(-z)
def sq(x): return x*x                                                # (x**2 is not a number for a ball around 0)
LAM=(2/arb.pi()).sqrt()
def top(*v):
    m=v[0].upper()
    for x in v[1:]: m=m.max(x.upper())
    return m
def low(*v): return -top(*[-x for x in v])                          # top is at least the highest, low at most the lowest
def shares(u,v): return sum((k*(arb(k)/(u+v)).log() for k in(u,v) if k),zero)
class Normal:
    """What Touch needs of a law: G, S, g, -(log G)'' and -(log S)'', and where G is u/(u+v)."""
    G=staticmethod(G_); S=staticmethod(lambda z:G_(-z)); g=staticmethod(g_); gG=staticmethod(lambda z:hz(-z)*(hz(-z)+z)); gS=staticmethod(lambda z:hz(z)*(hz(z)-z)); quant=staticmethod(lambda u,v:ndtri(u/(u+v)))
def around(x,y): return x.union(y)
class Open(Exception): pass
def cut(family,x,c,n,tl,tr):
    """The units by range and window, on the ages as given: {(p, q, l, r, exact): n}, without those that say nothing."""
    x=np.asarray(x,float); x=np.stack([x,x],1) if x.ndim==1 else x; least=0. if family in("LogNormal","Weibull","LogLogistic") else -INF; rows={}
    for (x0,x1),ci,ni,l,r in zip(x.tolist(),np.asarray(c).tolist(),np.asarray(n).tolist(),np.asarray(tl,float).tolist(),np.asarray(tr,float).tolist()):
        l=max(l,least); p,q=max(least if ci==-1 else x0,l),min(INF if ci==1 else x1,r)
        if ci==0 or p>l or q<r: w=(p,q,l,r,ci==0); rows[w]=rows.get(w,0)+ni
    return rows
def one_age(rows):
    """The verdict where the units name one age at most: each is found failed by it, running at it, or failed at it, so only z there counts."""
    if not rows: return "no information",None,{}
    if any(w[4] for w in rows): return "no limit",None,{}
    u=sum(n for w,n in rows.items() if w[1]<INF); v=sum(rows.values())-u
    return ("highest",shares(u,v),dict(common=True)) if u and v else ("none",zero,{})
class Data:
    """Rows (p, q, l, r, n, exact): the first four are places in t, the ages in order, from 0 to 1; -1 and M are the infinities."""
    def __init__(s,family,x,c,n,tl,tr):
        x=np.asarray(x,float); x=np.stack([x,x],1) if x.ndim==1 else x; log=s.log=family=="LogNormal"; raw=[]
        for (x0,x1),ci,ni,l,r in zip(x.tolist(),np.asarray(c).tolist(),np.asarray(n).tolist(),np.asarray(tl,float).tolist(),np.asarray(tr,float).tolist()):
            p,q=(-INF if ci==-1 else x0),(INF if ci==1 else x1)
            if log: p,q,l,r=(-INF if v<=0 else v for v in(p,q,l,r))
            p,q=max(p,l),min(q,r)
            if ni!=int(ni): raise ValueError("whole numbers of units only")
            if ci==0 or p>l or q<r: raw.append((p,q,l,r,int(ni),ci==0))
        ages=sorted({v for w in raw for v in w[:4] if abs(v)<INF}); s.M=M=len(ages); s.none=M<2
        if s.none: return
        at={v:i for i,v in enumerate(ages)}; at[-INF],at[INF]=-1,M; s.rows=[tuple(at[v] for v in w[:4])+w[4:] for w in raw]; s.ages=ages
        y=[arb(v).log() if log else arb(v) for v in ages]; w=y[-1]-y[0]; s.t=[zero]+[(v-y[0])/w for v in y[1:-1]]+[one]; s.N=sum(w[4] for w in raw); s.off=-w.log()*sum(w[4] for w in raw if w[5])-(sum((arb(w[0]).log()*w[4] for w in raw if w[5]),zero) if log else 0)
    def mirrored(s):
        o=object.__new__(type(s)); o.M=M=s.M; f=lambda i:M-1-i; o.t=[1-v for v in s.t[::-1]]; o.t[0],o.t[-1]=zero,one; o.rows=[(f(q),f(p),f(r),f(l),n,e) for p,q,l,r,n,e in s.rows]; o.N=s.N
        o.log=s.log; o.ages=[1/Fraction(v) if s.log else -Fraction(v) for v in s.ages[::-1]]; return o
    def balanced(s,run=False):
        """c1 of section 5 (with run: less what the units still running lose), 0 exactly, or a ball."""
        k=[0]*s.M
        for p,q,l,r,n,e in s.rows:
            if l>=0 and r<s.M:
                for i,m in((l,n),(r,n),(p,-n),(q,-n)): k[i]+=m
            elif run and l>=0 and q==s.M: k[p]-=2*n; k[l]+=2*n
        if not any(k): return 0
        if not s.log and sum(Fraction(a)*m for a,m in zip(s.ages,k))==0: return 0
        if s.log and max(map(abs,k))<200:                              # a sum of logs is 0 if the product is 1
            v=Fraction(1)
            for a,m in zip(s.ages,k): v*=Fraction(a)**m
            if v==1: return 0
        return sum((t*m for t,m in zip(s.t,k)),zero)/2
    def at(s,a,b,rows=None):
        """The share of each row at (a, b), and its slopes in a and b."""
        t,M=s.t,s.M; z=[a*v+b for v in t]; g=[g_(v) for v in z]; up=[float(v)>0 for v in z]; e=[G_(-v if u else v) for v,u in zip(z,up)]
        def mass(u,v):
            if u<0 and v==M: return one,zero,zero
            if u<0: m=1-e[v] if up[v] else e[v]; return m,g[v]*t[v]/m,g[v]/m
            if v==M: m=e[u] if up[u] else 1-e[u]; return m,-g[u]*t[u]/m,-g[u]/m
            m=e[u]-e[v] if up[u] else 1-e[u]-e[v] if up[v] else e[v]-e[u]; return m,(g[v]*t[v]-g[u]*t[u])/m,(g[v]-g[u])/m
        out=[]
        for p,q,l,r,n,ex in rows or s.rows:
            W,wa,wb=mass(l,r)
            if ex: out.append(((a*g[p]/W).log(),1/a-z[p]*t[p]-wa,-z[p]-wb))
            else: R,ra,rb=mass(p,q); out.append(((R/W).log(),ra-wa,rb-wb))
        return out
    def L(s,a,b): return sum((v*w[4] for (v,_,_),w in zip(s.at(a,b),s.rows)),zero)
    def edge(s,h,rows):
        """The same for the exponential law e^(-h y), h > 0: the share, and its slope in h. (No window without a lower limit.)"""
        t,M=s.t,s.M
        def mass(u,v):
            if v==M: return 1/h,-1/h
            d=t[v]-t[u]; x=(-h*d).exp(); return (1-x)/h,d*x/(1-x)-1/h                 # over e^(-h t_u): the log's slope in h
        out=[]
        for p,q,l,r,n,ex in rows:
            W,w=mass(l,r); R,x=(one,zero) if ex else mass(p,q); out.append((-h*(t[p]-t[l])+(R/W).log(),t[l]-t[p]+x-w))
        return out
def bend(zl,zr,dl,dr):
    """(6). An end that is not there: None."""
    if zl is not None and not zl<=-1 or zr is not None and not zr>=1: return None
    e=(G_(zl) if zl is not None else 0)+(G_(-zr) if zr is not None else 0); u=v=zero
    for z,d in((zl,dl),(zr,dr)):
        if z is not None: k=g_(z); u=u+abs(z)*k*d*d; v=v+k*d
    return u/(1-e)+sq(v/(1-e))
# ---- charts P and S: section 4 -------------------------------------------------------------------------------------------
def plane(s,box,c):
    a1,a2,b1,b2=(arb(v) for v in box); C=arb(c); a=(a1+a2)/2; b=(b1+b2)/2-a*C; Ra,Rb=(a2-a1)/2,(b2-b1)/2; t,M=s.t,s.M
    D=lambda i,ra=Ra,rb=Rb:abs(t[i]-C)*ra+rb; hi=lambda i:top(b2+a1*(t[i]-C),b2+a2*(t[i]-C)); lo=lambda i:low(b1+a1*(t[i]-C),b1+a2*(t[i]-C))
    zm=top(*[abs(v) for v in(b1-a1*C,b2-a1*C,b1-a2*C,b2-a2*C,b1+a1*(1-C),b2+a1*(1-C),b1+a2*(1-C),b2+a2*(1-C))])
    L=ga=gb=Q=Qa=ea=eb=zero; edge=box[0]==0 and c==0; memo={}
    for (v,va,vb),(p,q,l,r,n,ex) in zip(s.at(a,b),s.rows):
        L=L+v*n; ga=ga+va*n; gb=gb+vb*n
        if l>=0 and r<M:
            key=(l,r)
            if key not in memo: memo[key]=(hi(l),lo(r),t[r]-t[l])
            zl,zr,w=memo[key]; wr=zero if ex else t[q]-t[p]
            def cost(ra,rb):
                far=top(D(l,ra,rb),D(r,ra,rb)); x=2*w*ra*far+sq(wr*(a2*far+zm*ra))/4
                if a1>0: x=x.min(sq(ra/a1)+sq(far))                    # (each is an upper bound: the lower will do)
                y=bend(zl,zr,D(l,ra,rb),D(r,ra,rb)); return x if y is None else x.min(y)
            Q=Q+cost(Ra,Rb)*n; ea=ea+cost(Ra,zero)*n; eb=eb+cost(zero,Rb)*n
            if edge: o=2*a2+zm; Qa=Qa+n*(2*w*(Ra+Rb)+w*o*w*(o*Ra+a2*Rb)/2)
        elif l>=0 or r<M:
            i=l if l>=0 else r; y=bend(hi(i) if l>=0 else None,lo(i) if r<M else None,one,one); y=one if y is None or not y<1 else y; Q=Q+n*y*sq(D(i)); ea=ea+n*y*sq((t[i]-C)*Ra); eb=eb+n*y*sq(Rb)
        if edge and not (l>=0 and r<M):
            if ex or p>=0 and q<M: edge=False
            else:
                for i in(p,q,l,r):
                    if 0<=i<M: Qa=Qa+n*t[i]*D(i)                     # (p=l or q=r counts twice)
    s0,s1=abs(ga-C*gb)*Ra,abs(gb)*Rb; return L+s0+s1+Q/2,edge and ga+Qa<0,float(s0+ea/2)>=float(s1+eb/2),L
# ---- chart T: section 3 --------------------------------------------------------------------------------------------------
def moment(H,al,be): return 2*sq(al/H)+12*al*be/H**3+24*sq(be/sq(H)) if H>0 else None
def tilt(s,box):
    h1,h2,k1,k2=(arb(v) for v in box); h,k=(h1+h2)/2,(k1+k2)/2; Rh,Rk=(h2-h1)/2,(k2-k1)/2; t,M=s.t,s.M; base=zero; lost=False; rows=[]
    for w in s.rows:
        p,q,l,r,n,ex=w
        if l>=0: rows.append(w)
        elif ex: base=base+n*(k2.sqrt().min(h2/Z)*g_(arb(Z))/G_(arb(Z))).log(); lost=True   # (at the edge itself it has none)
        elif p>=0: base=base+n*(G_(arb(-Z))/G_(arb(Z))).log(); lost=True
    if not rows: return base,base<0 and not lost,False,True
    if box[3]>0:
        a=k.sqrt(); b=h/a; v=[(x,xb/a,(xa-b/a*xb)/(2*a)) for x,xa,xb in s.at(a,b,rows)]
    else: v=[(x,xh,zero) for x,xh in s.edge(h,rows)]
    U1=[];U2=[]; every=some=along=zero; add=lambda x,y:None if x is None or y is None else x+y
    for (x,xh,xk),(p,q,l,r,n,ex) in zip(v,rows):
        run=q==M; o=(lambda i,j:(t[j]-t[i],(t[j]**2-t[i]**2)/2)); y0=t[p] if run else None
        def curve(Rh,Rk):
            if ex: return zero
            if run: return moment(h1+k1*y0,Rh+y0*Rk,Rk/2)
            d,e=o(p,q); return sq(d*Rh+e*Rk)/4
        c0=curve(Rh,Rk); full=None if c0 is None else (x,xh,xk,c0,curve(Rh,zero),curve(zero,Rk))
        if run:
            d=t[p]-t[l]; line=(-h*d,-d,zero,zero,zero,zero); U2.append((line if full is None else full,n)); U1.append((line if full is None or not x+abs(xh)*Rh+abs(xk)*Rk+c0/2<-h1*d else full,n))
        else: U1.append((full,n)); U2.append((full,n))
        # the slopes over the box
        if r<M: d,e=o(l,r); dk=e*(d*Rh+e*Rk)/4; dh=d*(d*Rh+e*Rk)/4
        else:
            f=lambda y:(moment(h1+k1*y,one,zero),moment(h1+k1*y,y,half)); m=[f(t[l])]+([f(t[p])] if run else []); dh=None
            if any(u is None for u,_ in m): dk=None
            else:
                dk=top(*[w.sqrt()*(u.sqrt()*Rh+w.sqrt()*Rk) for u,w in m])
                if not run and not ex: d,e=o(p,q); dk=top(dk,e*(d*Rh+e*Rk)/4)
        every=add(every,None if dk is None else n*(xk+dk))
        if not run: some=add(some,None if dk is None else n*(xk+dk))
        along=add(along,-n*(t[p]-t[l]) if run else None if dh is None else n*(xh+dh))
    best=None
    for U in(U1,U2):
        S=[sum((w[i]*n for w,n in U),zero) for i in range(6)]; s0,s1=abs(S[1])*Rh,abs(S[2])*Rk; u=base+S[0]+s0+s1+S[3]/2
        best=u if best is None or u<best else best; first=float(s0+S[4]/2)>=float(s1+S[5]/2)     # (U2 comes last: only its costs shrink with the box)
    lt=lambda x:x is not None and x<0; falls=not lost and box[2]==0 and (lt(every) or lt(some)); corner=not lost and box[2]==0 and box[0]==0 and along is not None and some is not None and along+top(some,zero)*h2/Z**2<0
    return best,falls,corner,first
# ---- beyond: sections 7 and 8 --------------------------------------------------------------------------------------------
def cell(s,A,j,m1,m2,octave):
    """a >= A (or up to 2A), the mode in [m1, m2] (None: infinite), between the ages j-1 and j. A ceiling, or None."""
    A=arb(A); A2=2*A if octave else A; best=zero; grow=sinks=own=push=zero; t,M=s.t,s.M; far_own=False
    for p,q,l,r,n,ex in s.rows:
        for up in(True,False):
            if not (q<j if up else p>=j): continue                    # the row lies below the mode, or above it (its mirror image)
            near,far=(m1,m2) if up else (m2,m1); T=(lambda x:x) if up else (lambda x:-x); x=t[q] if up else t[p]; end=r if up else l; free=end==(M if up else -1)
            other=l if up else r; nofar=other==(-1 if up else M); de=T(near-x); room=None if free else T(t[end]-x); last=far is None; at_end=end==(q if up else p)
            if at_end:
                if not ex: continue                                    # nothing is lost on this side
                g=1+top((A2+A2**2*(de if last else T(far-x))).log(),zero-INF if nofar else -(T(x-t[other]).log())); best=best+n*g; grow=grow+2*n; own=own+n*last; continue
            D=de if free else low(de,room); D=D if D>0 else None; val=[]
            if D is not None: val.append(((2/D).log()-A**2*D*(4*de-D)/8,0,A**2*D*(4*de-D)/4,D/2) if ex else (-A**2*D*(2*de-D)/2,0,A**2*D*(2*de-D),D))
            if D is not None and not ex: val.append((-LAM*A*D,0,LAM*A*D,None))
            if ex: val.append((half+(top(A2.log(),-room.log()) if room is not None else A2.log()),1,zero,None))
            if octave and D is not None:                               # (7) of notes.md: the stretch from the mode on, at A and the near end
                f=lambda y:T(A*(y-near)); cut=zero if free or T(near-t[end])<0 else f(t[end]); zx=f(x); lo=(None if (p if up else q)==(-1 if up else M) else f(t[p if up else q]))
                m=lambda u,v:(G_(v)-(G_(u) if u is not None else 0)); W=m(zx,cut)
                if ex: val.append(((A*g_(zx)/W).log(),0,zero,None))
                else: R=m(lo,zx); val.append(((R/(R+W)).log(),0,zero,None))
            if not val: continue
            if last and s.ownends: val=[v for v in val if v[3] is not None] or [v for v in val if ex]
            if not val: continue
            v=min(val,key=lambda v:float(v[0])); best=best+n*v[0]; grow=grow+n*v[1]; sinks=sinks+n*v[2]; push=push+n*(v[3] if v[3] is not None and last else 0)
    if s.ownends and (m1 is None or m2 is None) and not A*push>=own: return None
    if not octave and not grow<=sinks: return None
    return best
def steep(s,A,thr,octave,skip=None):
    """Every cell of the mode under thr? skip=(m1, m2, i): left out, next to the age i."""
    t,M=s.t,s.M; todo=[(0,None,arb(-4)),(0,arb(-4),arb(-1)),(0,arb(-1),t[0])]+[(j,t[j-1],t[j]) for j in range(1,M)]+[(M,t[M-1],arb(2)),(M,arb(2),arb(5)),(M,arb(5),None)]; k=0
    if skip:
        x,y,i=skip; assert (not i or t[i-1]<x) and (i+1==M or y<t[i+1]); todo=[c for c in todo if c[0] not in(i,i+1)]+[(i,t[i-1] if i else None,x),(i+1,y,t[i+1] if i+1<M else None)]
    while todo:
        j,m1,m2=todo.pop(); u=cell(s,A,j,m1,m2,octave); k+=1
        if u is not None and u<thr: continue
        if k>3000 or m1 is not None and m2 is not None and float(m2-m1)<1e-9 or m1 is None and float(m2)<-1e5 or m2 is None and float(m1)>1e5: return False
        m=arb(float(2*m2-1 if m1 is None else 2*m1 if m2 is None else (m1+m2)/2)); todo+=[(j,m1,m),(j,m,m2)]
    return True
def far_tail(s,A,H):
    A,H=arb(A),arb(H); t,M=s.t,s.M; u=own=E=zero; z=arb(Z).max(H/A)
    for p,q,l,r,n,ex in s.rows:
        if l>=0:
            if p>l: D=t[p]-t[l]; u=u+n*((2/D).log()-H*D/2 if ex else -H*D); E=E+n*(D/2 if ex else D)
            elif ex: x=((H+(A*A).min(sq(H/Z))*t[p])*(1+one/Z)).log(); u=u+n*(1+(x if r==M else top(x,-(t[r]-t[l]).log()))); own=own+n
        elif ex or p>=0: u=u+n*((A*g_(z)/G_(z)) if ex else G_(-z)/G_(z)).log(); E=E+(n*z/A if H>=Z*A else 0)
    return u if 2*own<=H*E else None
# ---- ranges that only touch: section 6 -----------------------------------------------------------------------------------
class Touch:
    def __init__(o,s,c):
        o.s,o.c=s,c; t,M=s.t,s.M; o.u=sum(w[4] for w in s.rows if w[1]==c and w[3]>c); o.v=sum(w[4] for w in s.rows if w[0]==c and w[2]<c); o.B=shares(o.u,o.v); o.F=F=getattr(s,"law",Normal); o.mid=float(F.quant(o.u,o.v)) if o.u and o.v else 0.
        d=[t[c]-t[c-1]] if c else []; d+=[t[c+1]-t[c]] if c+1<M else []; o.d=low(*d); o.terms={}; o.open=[]; o.beyond=[]
        kind=lambda lo,hi:"S" if lo==c else "G" if hi==c else "1"
        for p,q,l,r,n,ex in s.rows:
            if l>c or r<c:
                if l>c and q<r: o.beyond.append(("R",l,q,r,n))
                if r<c and p>l: o.beyond.append(("L",r,p,l,n))
                continue
            far=lambda lo,hi:([("L",lo)] if 0<=lo<c else [])+([("R",hi)] if c<hi<M else []); f=far(l,r)
            for k in far(p,q): o.terms.setdefault(k,[]).append((n,kind(p,q)))
            for k in f: o.terms.setdefault(k,[]).append((-n,kind(l,r)))
            if kind(p,q)!=kind(l,r): o.open.append((f,n))
        # windows that agree on one side: (side, terms, pairs, the age l* or r*)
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
    def common(o):
        """Section 1: do all that touch at c fit one window? None if not, else whether every member falls short of the best split."""
        c=o.c; E=[w for w in o.s.rows if w[1]==c<w[3]]; T=[w for w in o.s.rows if w[0]==c>w[2]]; lo,hi=max(w[2] for w in T),max(w[3] for w in T)
        if any(w[2]<lo or w[3]<hi for w in E): return None
        return len(E)+len(T)<len(o.s.rows) or any(w[:4]!=(lo,c,lo,hi) for w in E) or any(w[:4]!=(c,hi,lo,hi) for w in T)
    def dist(o,i): return abs(o.s.t[i]-o.s.t[o.c]) if 0<=i<o.s.M else None
    def farther(o,i,j):
        """Is the age i at least as far from c as j, exactly?"""
        x=[Fraction(o.s.ages[k]) for k in(i,j,o.c)]; d=lambda v:max(v/x[2],x[2]/v) if o.s.log else abs(v-x[2]); return d(x[0])>=d(x[1])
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
    def z(o,k,s,a): d=o.dist(k[1]); return a*d-s if k[0]=="L" else a*d+s
    def under(o,a,s1,s2):
        """under_, with the ends of both sides, or without those of one on which the windows agree: L <= B + the other side's gains, less losses."""
        if o.under_(a,s1,s2,{k:[(n,i,False) for n,i in v] for k,v in o.terms.items()},o.pairs,one,None): return True
        for side,terms,square,i in o.sides:
            y=zero if not 0<=i<o.s.M else top(*[o.e((side,i),s,a) for s in(s1,s2)])
            if y<half and o.under_(a,s1,s2,terms,square,1/(1-y),side): return True
        return False
    def under_(o,a,s1,s2,terms,square,more,side):
        """L < B for every a' >= a and s in [s1, s2]? Losses against gains, each a product of terms, compared at a where their ratio is at most its
        value at a for every a' >= a (refs). side: where the windows agree, or None."""
        both=side is None; F=o.F; S=(s1,s2); share=arb(o.u)/(o.u+o.v); m=top(abs(s1),abs(s2)); lacks=[sum((o.e(k,s2 if k[0]=="L" else s1,a) for k in f if k[0]!=side),zero) for f,n in o.open]; lacks=top(*lacks) if lacks else zero
        lacks=lacks*more                                                                          # (what a touching window lacks of 1, or at its other end of the part the windows agree on: less for a larger a)
        if not o.enough(a,m) or not lacks<=half: return False
        at=o.most(s1,s2) if both else o.B; box=around(s1,s2); w={"1":one,"G":1/F.G(box),"S":1/F.S(box)}; N={}
        w={k:(low(v),top(v)) for k,v in w.items()}
        for k,v in terms.items():                                      # losses less gains; a window that touches gains `more` times its own
            tot={}
            for n,i,own in v: j=(i,own and n<0); tot[j]=tot.get(j,0)+n
            if any(tot.values()): N[k]=sum((n*w[i][0 if n>0 else 1]*(more if own else 1) for (i,own),n in tot.items() if n),zero)
        hi=lambda k:top(*[o.e(k,s,a) for s in S]); gains=[((k,),-v) for k,v in N.items() if not v>=0]
        # -log(1-x) <= x + x^2/(2(1-x)) for a touching window; for the others (1-x')/(1-x) is at most what its first two orders say, x' >= x
        gm_=1/(1-lacks); two={}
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
        less=[]                                                            # second-order losses, to hold gains against
        for j,x in two.items():
            g=x[0]+extra.pop(j,zero)
            if g<0: less.append((j,-g))
            elif not g<=0: gains.append((j,g))
        gains+=list(extra.items())
        for v,ok,most in o.refs(N,S,a,m,less):
            tot=zero
            for ks,g in gains:
                if not ok(ks): tot=None; break
                x=abs(g)
                for j in ks: x=x*most(j)
                tot=tot+x
            if tot is not None and tot<v: return True
        return False
    def enough(o,a,m): return a*o.d-m>=1                                                    # (the hazard's bounds in refs are for z >= 0)
    def refs(o,N,S,a,m,less):
        """[(a loss, which products of gains it can be held against, the most of a term)]: the ratio falls with a if the gains' hazards times their
        distances add up to more; z < hazard < z + 0.8 at z >= 0 makes that a condition linear in a, and farther ends on either side meet it."""
        d=lambda k:o.dist(k[1]); hi=lambda k:top(*[o.e(k,s,a) for s in S]); lo=lambda k:low(*[o.e(k,s,a) for s in S]); out=[]
        def test(D2,rate,k):
            def ok(ks):
                if k and len(ks)==1 and o.farther(ks[0][1],k[1]) and all((-s if ks[0][0]=="L" else s)>=(-s if k[0]=="L" else s) or o.z(ks[0],s,a)>=o.z(k,s,a) for s in S): return True
                return sum((d(j)**2 for j in ks),zero)>=D2 and all(sum((d(j)*o.z(j,s,a) for j in ks),zero)>=f for s,f in zip(S,rate))
            return ok
        for k,v in N.items():
            if v>0: out.append((v*lo(k),test(d(k)**2,[d(k)*(o.z(k,s,a)+EIGHT) for s in S],k),hi))
        for ks,g in less: out.append((g*lo(ks[0])*lo(ks[1]),test(sum((d(k)**2 for k in ks),zero),[sum((d(k)*(o.z(k,s,a)+EIGHT) for k in ks),zero) for s in S],None),hi))
        for side,l,q,r,n in o.beyond:
            zl,zq=([o.z((side,i),s,a) for s in S] for i in(l,q))
            if all(v>=0 for v in zl):
                rho=top(*[G_(-o.z((side,r),s,a))/G_(-y) for s,y in zip(S,zq)]) if 0<=r<o.s.M else zero
                out.append((n*low(*[G_(-y)/G_(-x) for x,y in zip(zl,zq)])*(1-rho),test(o.dist(q)**2-o.dist(l)**2,[o.dist(q)*(y+EIGHT)-o.dist(l)*x for x,y in zip(zl,zq)],None),hi))
        return out
    def reach(o,a):
        w=arb(1)/64; m=arb(round(o.mid*64))/64
        if not o.under(a,m-w,m+w): return None
        out=[]
        for sg in(-1,1):
            k=1
            while k<50 and o.under(a,*((m+k*w,m+(k+1)*w) if sg>0 else (m-(k+1)*w,m-k*w))): k+=1
            out.append(m+sg*k*w)
        return out
    def ends(o,A,near):
        """For a >= A, the mode within d/2 of c, and s outside near (None: anywhere), which has to hold s*."""
        if near and not G_(near[0])<arb(o.u)/(o.u+o.v)<G_(near[1]): near=None
        return (top(o.T(near[0]),o.T(near[1])) if near else o.B)-(o.u+o.v)*(1-2*G_(-A*o.d/2)).log()
    def above(o):
        """A member above B, far out: at s*, or one Newton step from it, as the gain can be of second order."""
        try:
            for k in(3,4,6,8,12,16,24,40):
                ctx.prec=PREC+6*k*k; D=Data(*o.s.source); t=Touch(D,o.c); a=arb(float(k/float(o.d))); s=arb(o.mid); p=arb(o.u)/(o.u+o.v)
                for _ in range(12): s=(s-(G_(s)-p)/g_(s)).mid()
                c=o.u*hz(-s)*(hz(-s)+s)+o.v*hz(s)*(hz(s)-s)
                for _ in(0,1):
                    b=(s-a*D.t[o.c]).mid(); v=D.at(a,b)
                    if sum((x[0]*w[4] for x,w in zip(v,D.rows)),zero)>t.B: return float(a),float(b),k
                    s=(s+sum((x[2]*w[4] for x,w in zip(v,D.rows)),zero)/c).mid()
        finally: ctx.prec=PREC
# ---- a flat law with no slope: section 5 ---------------------------------------------------------------------------------
class Flat:
    def __init__(f,s,c1):
        t,M=s.t,s.M; f.c1,f.s=c1,s; f.closed=[w for w in s.rows if w[2]>=0 and w[3]<M]; f.c2=sum((n*(t[l]**2+t[l]*t[r]+t[r]**2-t[p]**2-t[p]*t[q]-t[q]**2)/6 for p,q,l,r,n,e in f.closed),zero)
        both=[w for w in s.rows if w[2]<0 and w[3]==M]; f.u,f.v=sum(w[4] for w in both if w[1]<M),sum(w[4] for w in both if w[0]>=0)
        f.up=sum((n*(t[p]-t[l]) for p,q,l,r,n,e in s.rows if l>=0 and r==M),zero)+sum((w[4]*t[w[0]] for w in both if w[0]>=0),zero); f.dn=sum((n*(t[r]-t[q]) for p,q,l,r,n,e in s.rows if l<0 and r<M),zero); f.qq=sum((w[4]*t[w[1]] for w in both if w[1]<M),zero)
    def curve(f,lo,hi,h,k):
        t=f.s.t; u=zero; lo=lo.max(zero)
        for p,q,l,r,n,e in f.closed: w,v=(zero if e else t[q]-t[p]),t[r]-t[l]; u=u+n*(sq(hi*w)*((h+k)*w).exp()-sq(lo*v)*(-(h+k)*v).exp())/24
        return u
    def column(f,a0,m=128):
        A=arb(a0); w=(2*Z+2*A)/m; T=lambda b:(f.u*G_(b).log() if f.u else 0)+(f.v*G_(-b).log() if f.v else 0); B=shares(f.u,f.v); share=arb(f.u)/(f.u+f.v) if f.u+f.v else None
        for i in range(m):
            b1=-Z-A+i*w; b2=b1+w; lo,hi=(zero if 2*i<m<2*i+2 or m in(2*i,2*i+2) else low(abs(b1),abs(b2))),top(abs(b1),abs(b2)); S2=f.c2+f.curve(lo-A,hi+A,hi*A,A*A)
            open_=-f.up*hz(b1)-f.dn*hz(-b2-A)+f.qq*hz(-b1); flat=isinstance(f.c1,int) and not (f.qq>0) and not (f.up>0 or f.dn>0); S1=(zero if isinstance(f.c1,int) else top(b1*f.c1,b2*f.c1))+open_
            room=B-T(b2) if share is not None and G_(b2)<share else B-T(b1) if share is not None and G_(b1)>share else zero
            if not (flat and S2<0 or S1<0 and S1+A*S2<0 or A*top(S1,zero)+A*A*top(S2,zero)<room): return False
        return True
    def corner(f,h0):
        h0=arb(h0)
        if f.v and not f.v*(G_(arb(-Z))/G_(arb(Z))).log()<shares(f.u,f.v): return False
        c=f.s.balanced(True); z=h0/Z**2; return (isinstance(c,int) or c<0) and top(f.c2,zero)/Z**2+f.curve(1-z,1+z,h0,h0*z)<0
def counted(s,law):
    """Section 1's counts: is their ceiling B itself, exactly, with a row to spare? law: ('one age', u, v), or ('falls', the data as they
    are or mirrored, the rate)."""
    if any(w[5] for w in s.rows): return False
    groups={}; rest=False; cut=[]
    for w in s.rows: groups.setdefault(w[2:4],[]).append(w)
    for (l,r),G in groups.items():
        c=[(float(shares(sum(w[4] for w in G if w[1]<=t),sum(w[4] for w in G if w[0]>=t))),t) for t in range(s.M)]; _,t=min(c); u,v=sum(w[4] for w in G if w[1]<=t),sum(w[4] for w in G if w[0]>=t)
        if u and v: cut.append((l,r,t,u,v,G)); rest|=any(w[0]<t<w[1] for w in G)
        else: rest=True
    if len(cut)!=1 or not rest: return False
    l,r,t,u,v,G=cut[0]
    if law[0]=="one age": return {u,v}=={law[1],law[2]}
    if law[0]=="flat":                                                 # units seen from no age on and to no age: any split, by b
        return l<0 and r==s.M and not any(w[2]>=0 and w[3]<s.M for w in s.rows) and sum(w[4] for w in s.rows if w[2:4]==(l,r) and w[1]<r)==u and sum(w[4] for w in s.rows if w[2:4]==(l,r) and w[0]>=0)==v
    # an exponential law splits a closed window in any way as its rate goes: B is the best split if that window's two sides are all it is of
    if law[0] not in("falls","rises"): return False
    D,h=law[1:]; at=[w for w in D.rows if w[2]>=0]; a=sorted({w[:4] for w in at})
    if any(w[2]<0<=w[0] for w in D.rows) or len(a)!=2: return False
    (p,q,l,r),(p2,q2,l2,r2)=a; u,v=(sum(w[4] for w in at if w[:4]==k) for k in a); t=D.t
    if not (l==l2==p and r==r2==q2 and q==p2): return False
    low_=lambda h:(1-(-h*(t[q]-t[l])).exp())/((1-(-h*(t[r]-t[l])).exp()) if r<D.M else 1); return bool(low_(h*(1-2.**-20))<arb(u)/(u+v)) and bool(low_(h*(1+2.**-20))>arb(u)/(u+v))
# ---- the whole half-plane ------------------------------------------------------------------------------------------------
def certify(family,x,c,n,tl,tr,tol=1e-6,budget=60_000,hint=None):
    t0=time.perf_counter(); s=Data(family,x,c,n,tl,tr); s.source=(family,x,c,n,tl,tr); info={}
    if s.none: return one_age(cut(family,x,c,n,tl,tr))
    M=s.M; late=[w[0] for w in s.rows if w[0]>w[2]]; early=[w[1] for w in s.rows if w[1]<w[3]]; lo,hi=max(late,default=-1),min(early,default=M); exact=any(w[5] for w in s.rows)
    if lo<=hi and exact: return "no limit",None,info
    if lo<hi: return "none",zero,info
    P=problem(family,x,c,n,tl,tr); word,_,at,_,why=hint or normal.decide(P); info["hint"]=word
    if word.startswith("open") or word=="none by tol": word="none"        # (its strict test is in ordinary floating point: this one is not)
    m=s.mirrored(); s.ownends=m.ownends=any(w[5] and (w[0]==w[2] or w[1]==w[3]) for w in s.rows); touch=Touch(s,lo) if lo==hi else None; c1=s.balanced(); m_c1=-c1 if not isinstance(c1,int) else 0
    if touch and touch.common() is not None: return ("none" if touch.common() else "highest"),touch.B,dict(info,common=True)
    # the limit laws: values that L gets as near to as you like
    laws=[]
    if touch: laws.append(("one age",touch.B))
    if all((w[2]>=0 and w[3]<M) or not (w[5] or w[0]>=0 and w[1]<M) for w in s.rows):
        f=Flat(s,c1); laws.append(("flat",sum((w[4]*((one if w[5] else s.t[w[1]]-s.t[w[0]])/(s.t[w[3]]-s.t[w[2]])).log() for w in f.closed),zero)+shares(f.u,f.v)))
    for v,kind,h in normal.limits(P):
        D=s if kind=="falls" else m
        if h and not any(w[2]<0 and (w[5] or w[0]>=0) for w in D.rows): r=[w for w in D.rows if w[2]>=0]; laws.append((kind,sum((v*w[4] for (v,_),w in zip(D.edge(arb(h),r),r)),zero)))
    law,B=max(laws,key=lambda v:float(v[1]),default=("",None)); info["law"]=law; rate=next((h for _,k,h in normal.limits(P) if k==law),None); strict=word=="none"
    if strict and why.get("counted"): return ("none" if counted(s,("one age",touch.u,touch.v) if law=="one age" else (law,s if law=="falls" else m,arb(rate or 0.))) else "open: counts"),B,info
    if strict and B is None: return "open: no limit law",None,info
    if strict: thr=low(B); best=None
    elif why.get("reached"):
        r=touch.above()
        if not r: return "open: reached",None,info
        best=touch.B; thr=low(best)+tol; info["reached"]=r
    else: a,b=(arb(float(v)) for v in at); best=low(s.L(a,b)); thr=best+tol
    near=[]
    if touch and strict and law=="one age":
        for k in(2,2.5,3,4,5,6,8,12):
            a=arb(float(k/float(touch.d))); r=touch.reach(a)
            if r: near.append((a,r))
    def ends(A):
        if not touch: return True
        r=[v for a,v in near if a<=A]; return (r or not near and not (strict and law=="one age")) and touch.ends(arb(A),r[-1] if r else None)<thr
    d=touch.d/2 if touch else None; skip=(s.t[lo]-d,s.t[lo]+d,lo) if touch else None
    try:
        A=max(8.,float(why.get("A",8.)))
        while not (ends(A) and steep(s,A,thr,False,skip)):
            A*=2
            if A>1e7: raise Open("steep")
        while A>8 and ends(A/2) and steep(s,A/2,thr,True,skip): A/=2
        info["A"]=A; Hs=[]
        for D in(s,m):
            H=16.
            while True:
                u=far_tail(D,A,H)
                if u is not None and u<thr: break
                H*=2
                if H>1e6: raise Open("far tail")
            Hs.append(H)
        count=dict(P=0,S=0,T=0); flat=0.; h0=[0.,0.]
        if strict and law=="flat":
            flat=next((v for v in(.0625,.015625,.00390625) if f.column(v)),0.); fm=Flat(m,m_c1); h0=[next((v for v in(.25,.0625,.015625) if g.corner(v)),0.) for g in(f,fm)]
        def sweep(ch,todo,test):
            while todo:
                b=todo.pop(); count[ch]+=1
                if sum(count.values())>budget: raise Open("budget in chart "+ch)
                ok,first=test(b)
                if ok: continue
                x1,x2,y1,y2=b
                if first: v=(x1+x2)/2; todo+=[(x1,v,y1,y2),(v,x2,y1,y2)]
                else: v=(y1+y2)/2; todo+=[(x1,x2,y1,v),(x1,x2,v,y2)]
        As=1. if touch else 8.; cS=float(s.t[lo]) if touch else (min(1.,max(0.,float(-at[1]/at[0]))) if at else .5)
        def boxes(a1,a2,c):
            g=np.linspace(-Z-a2*(1-c)-1e-9,Z+a2*c+1e-9,max(3,int(np.ceil((2*Z+a2)/max(1.5,min(a2/2,4))))+1)); return [(a1,a2,float(u),float(v)) for u,v in zip(g[:-1],g[1:])]
        def inP(c):
            def test(b):
                a1,a2,b1,b2=(arb(v) for v in b)
                if b1-c*a2>=Z or b2+a2*0+a1*(1-c)<=-Z and b2+a2*(1-c)<=-Z: return True,0
                u,down,first,L=plane(s,b,c)
                return u<thr or strict and down,first
            return test
        def inS(b):
            a1,a2,b1,b2=(arb(v) for v in b); C=arb(cS)
            if b1-C*a1>=Z and b1-C*a2>=Z or b2+a1*(1-C)<=-Z and b2+a2*(1-C)<=-Z: return True,0
            if touch:
                e=(s.t[lo]-C)*a2; s1,s2=low(b1-abs(e)),top(b2+abs(e)); u=touch.over(a1,s1,s2)   # (s is taken at the age itself, not at its nearest number)
                if u is not None and u<thr: return True,0
                if any(a1>=a and s1>=r[0] and s2<=r[1] for a,r in near): return True,0
            u,_,first,L=plane(s,b,cS); return bool(u<thr),first
        ga=[0.]+[2.**-k for k in(4,3,2,1,0)]+[2.,4.,8.]; ga=sorted({v for v in ga if v<=As}|({flat} if flat else set())); todo=[]
        for a1,a2 in zip(ga[:-1],ga[1:]):
            if a2>flat: todo+=boxes(a1,a2,0.)
        sweep("P",todo,inP(0.)); todo=[]; a=As
        while a<A: todo+=boxes(a,2*a,cS); a*=2
        sweep("S",todo,inS)
        for D,H,h in zip((s,m),Hs,h0):
            def inT(b):
                h1,h2,k1,k2=(arb(v) for v in b)
                if h2*h2<=Z*Z*k1: return True,0
                u,falls,corner,first=tilt(D,b)
                if strict and b[2]==0: first=b[1]-b[0]>=b[3]-b[2]               # beside an edge the slope has to settle, not the ceiling
                return u<thr or strict and (falls or corner),first
            e=[h]; v=2.**-6
            while v<H:
                if v>h: e.append(v)
                v*=2
            e.append(H); sweep("T",[(x,y,0.,min((y/Z)**2*(1+1e-12),A*A)) for x,y in zip(e[:-1],e[1:])],inT)
            if not strict and not any(w[2]<0 and (w[5] or w[0]>=0) for w in D.rows):   # every exponential law is under the best member
                sweep("T",[(x,y,0.,0.) for x,y in zip(e[:-1],e[1:])],lambda b:(tilt(D,b)[0]<best,True))
                while True:
                    u=far_tail(D,A,H)
                    if u is not None and u<best: break
                    sweep("T",[(H,2*H,0.,0.)],lambda b:(tilt(D,b)[0]<best,True)); H*=2
        if not strict and any(not v<best for k,v in laws if not (why.get("reached") and k=="one age")): raise Open("a law as high as the best member")
    except Open as e: info["t"]=time.perf_counter()-t0; return "open: "+str(e),None,info
    info.update(count=count,t=time.perf_counter()-t0); return word,(B if strict else best)+s.off,info
