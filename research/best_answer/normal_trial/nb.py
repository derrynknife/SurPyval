"""Normal with any censoring and any windows: B from the data, and my own likelihood to test it with.
A row is (l, r, tl, tr). s = mu/sigma^2, a = 1/sigma."""
import numpy as np, itertools
from scipy.special import erfcx, erf, log_ndtr
from scipy.optimize import minimize_scalar, minimize, brentq
inf=float("inf"); R2=2**.5; H=.918938533204672742
np.seterr(all="ignore")
# ---------- my own likelihood, accurate far out: the large exponents cancel in algebra, not in numbers
def _part(l,r,a,s):
    u=a*l-s/a; v=a*r-s/a; wd=a*(r-l); fin=abs(l)<inf and abs(r)<inf; q=np.exp(-wd*(a*(l+r)-2*s/a)/2) if fin else 0.; qd=np.exp(wd*(a*(l+r)-2*s/a)/2) if fin else 0.
    up=.5*erfcx(u/R2)-(.5*q*erfcx(v/R2) if r<inf else 0)
    dn=.5*erfcx(-v/R2)-(.5*qd*erfcx(-u/R2) if l>-inf else 0)
    mid=.5*(erf(v/R2)-erf(u/R2))
    side=np.where(u>=0,1,np.where(v<=0,-1,0)); M=np.log(np.where(side==1,up,np.where(side==-1,dn,mid)))
    if abs(l)<inf and abs(r)<inf:   # a*width < 1e-3: exp(-(|near end|+t)^2/2) = e^(-near^2/2) e^(-near t)(1 - t^2/2 + ..)
        h=np.abs(np.where(side==1,u,v)); y=h*wd; g=np.where(y>1e-8,-np.expm1(-y)/np.where(y>0,y,1),1-y/2)
        t2=np.where(y>1e-3,(2-np.exp(-y)*(y*y+2*y+2))/np.where(y>0,y**3,1),1/3-y/4)   # mean of (t/wd)^2 e^(-y t/wd)
        M=np.where((wd<1e-3)&(side!=0),np.log(wd)-H+np.log(g-wd*wd/2*t2),M)
    return side,M,u,v
def row(rw,a,s):
    l,r,tl,tr=rw; a,s=np.broadcast_arrays(np.asarray(a,float),np.asarray(s,float))
    if tl==-inf and tr==inf: w=np.zeros(a.shape,int); mw=np.zeros(a.shape); wu=wv=np.zeros(a.shape)
    else: w,mw,wu,wv=_part(tl,tr,a,s)
    if l==r: p=np.ones(a.shape,int); mp=np.log(a)-H; pu=pv=a*l-s/a
    else: p,mp,pu,pv=_part(l,r,a,s)
    e=np.zeros(a.shape)
    for i,(q,qe) in {1:(l,pu),-1:(r,pv)}.items():
        if abs(q)==inf: continue
        for j,t in {0:None,1:tl,-1:tr}.items():
            k=(p==i)&(w==j)
            if j==0: e=np.where(k,-qe**2/2,e)
            elif abs(t)<inf: e=np.where(k,s*(q-t)-a*a/2*(q-t)*(q+t),e)
    out=e+mp-mw
    return np.where(np.isnan(out),-inf,out)
def L(rows,a,s): return sum(row(r,a,s) for r in rows)
# ---------- B
def tilt(l,r,s):   # log of the integral of exp(s(x-l0)) over (l,r), with its reference l0, and the mean of x^2
    if l==r: return s*l
    w=r-l
    if abs(s*w)<1e-9: return s*(l+r)/2+np.log(w)
    return (s*r+np.log(-np.expm1(-s*w)/s)) if s>0 else (s*l+np.log(np.expm1(s*w)/s))
def kind(r): return ("w" if r[2]==-inf and r[3]==inf else "u" if r[3]==inf else "d" if r[2]==-inf else "f")
def E(rows,s):
    t=0.
    for r in rows:
        k=kind(r); up=r[1]==r[3]==inf; dn=r[0]==r[2]==-inf
        if k=="f": t+=tilt(r[0],r[1],s)-tilt(r[2],r[3],s)
        elif s>0:
            if up: continue
            if k=="d": t+=(s*r[0] if r[0]==r[1] else s*r[1]+np.log(-(np.expm1(-s*(r[1]-r[0])) if r[0]>-inf else -1)/s))-(s*r[3]-np.log(s))
            else: return -inf
        else:
            if dn: continue
            if k=="u": t+=(s*r[0] if r[0]==r[1] else s*r[0]+np.log(-(np.expm1(s*(r[1]-r[0])) if r[1]<inf else -1)/-s))-(s*r[2]-np.log(-s))
            else: return -inf
    return t
def share(x,y): n=x+y; return sum(i*np.log(i/n) for i in (x,y) if i)
def spread(rows):  # sigma -> inf with mu/sigma = b fixed: whole-line rows are a coin, windows are uniform
    t=0.; hi=lo=0
    for r in rows:
        k=kind(r); up=r[1]==r[3]==inf; dn=r[0]==r[2]==-inf
        if k=="f": t+=tilt(r[0],r[1],0.)-tilt(r[2],r[3],0.)
        elif k=="w":
            if up: hi+=1
            elif dn: lo+=1
            else: return -inf,None
        elif not((k=="u" and up) or (k=="d" and dn)): return -inf,None
    return t+share(hi,lo),(hi,lo)
def point(rows,m):  # sigma -> 0 about m, or mu -> +-inf
    hi=lo=0; dens=False
    for l,r,tl,tr in rows:
        p=min(max(m,tl),tr)
        if abs(p)==inf:
            if (p>0 and r==inf) or (p<0 and l==-inf): continue
            return -inf
        if not l<=p<=r: return -inf
        if l==r: dens=True
        elif p==l and tl<p: hi+=1
        elif p==r and p<tr: lo+=1
    return inf if dens else share(hi,lo)
def scaled(rows):
    """The rows with every finite end between 0 and 1, and the width that takes them back."""
    f=[q for r in rows for q in r if abs(q)<inf]; lo,h=min(f),max(f)-min(f); h=h or 1.
    return [tuple((q-lo)/h if abs(q)<inf else q for q in r) for r in rows],h
def bound(rows):
    """(B, where, s): s belongs to the ages as `scaled` has them."""
    rows,h=scaled(rows); B,wh,s=_bound(rows); return B-sum(r[0]==r[1] for r in rows)*np.log(h),wh,s
def _bound(rows):
    ends=sorted({q for r in rows for q in r if abs(q)<inf})
    ms=[-inf,inf]+ends+[(x+y)/2 for x,y in zip(ends,ends[1:])]+([ends[0]-1,ends[-1]+1] if ends else [])
    best=max(((point(rows,m),"point",m) for m in ms),key=lambda t:t[0])
    v,c=spread(rows)
    if v>best[0]: best=(v,"spread",c)
    for sg in (-1,1):
        g=sg*np.geomspace(1e-6,1e8,140); f=[E(rows,x) for x in g]; i=int(np.argmax(f))
        if f[i]==-inf: continue
        lo,hi=np.log(abs(g[max(i-1,0)])),np.log(abs(g[min(i+1,139)]))
        o=minimize_scalar(lambda t:-E(rows,sg*np.exp(t)),bounds=(lo,hi),method="bounded",options=dict(xatol=1e-10))
        if -o.fun>best[0]+1e-9:
            q=sg*np.exp(o.x); y=lambda z: sum(0. if ((kind(r) in "wu" and z>0 and r[1]==inf) or (kind(r) in "wd" and z<0 and r[0]==-inf)) else x1(r[0],r[1],z)-x1(r[2],r[3],z) for r in rows)
            try: q=brentq(y,q*(1-1e-4),q*(1+1e-4),xtol=1e-15,rtol=1e-14)
            except ValueError: pass
            best=(max(-o.fun,E(rows,q)),"tilt",q)
    return best
_G=np.polynomial.legendre.leggauss(60)
def _off(w,c):  # means of u and u^2 under exp(-c u) on (0,w), u measured from the heavy end
    if c*w<1: x,g=_G; u=w/2*(1+x); e=np.exp(-c*u)*g; return (e*u).sum()/e.sum(),(e*u*u).sum()/e.sum()
    e=np.exp(-c*w); return 1/c-(w*e/(1-e) if e else 0.),(2/c**2-(e*(w*w+2*w/c+2/c**2) if e else 0.))/(1-e)
def x1(l,r,s):  # mean of x under exp(sx) on (l,r)
    if l==r: return l
    if r==inf: return l-1/s
    if l==-inf: return r-1/s
    m=_off(r-l,abs(s))[0]; return r-m if s>0 else l+m
def x2(l,r,s):  # mean of x^2 under exp(sx) on (l,r)
    if l==r: return l*l
    if r==inf: k=-s; return l*l+2*l/k+2/k**2
    if l==-inf: k=s; return r*r-2*r/k+2/k**2
    m,q=_off(r-l,abs(s)); return r*r-2*r*m+q if s>0 else l*l+2*l*m+q
def verdict(rows):
    """Before any fit: 'none' (proven), 'maximum' (proven) or 'compare' (the fit has to beat B). A slope inside its own
    rounding decides nothing."""
    first,B=rows,bound(rows)[0]; rows,_=scaled(rows); b0,wh,q=_bound(rows)
    if B==inf: return "none",B,"everything at one age"
    if B==-inf: return "maximum",B,"every edge is hopeless"
    exact=all(r[0]==r[1] for r in rows)
    if b0==0 and not any(r[0]==r[1] for r in rows) and any(r[:2]!=r[2:] for r in rows): return "none",B,"every row certain"
    if wh=="point": return "compare",B,wh
    if wh=="tilt":
        g=size=0.
        for r in rows:
            k=kind(r)
            if (k in "wu" and q>0 and r[1]==inf) or (k in "wd" and q<0 and r[0]==-inf): continue
            u,v=x2(r[0],r[1],q),x2(r[2],r[3],q); g+=u-v; size+=abs(u)+abs(v)
        if 1e-5<abs(q)<1e7:
            if g<-1e-8*size: return "maximum",B,"slope"
            if exact and g>1e-8*size: return "none",B,"slope, one hill"
        return "compare",B,wh
    hi,lo=q
    if hi and lo:
        if all(kind(r)=="w" for r in rows):   # exact: the mean age of those found failed against that of those still working
            from fractions import Fraction as Q
            f=sum(Q(r[1]) for r in first if r[1]<inf)/lo; w=sum(Q(r[0]) for r in first if r[0]>-inf)/hi
            return ("maximum",B,"slope") if f>w else ("none",B,"failed not older than working")
        from scipy.special import ndtri
        b=ndtri(hi/(hi+lo)); ph=np.exp(-b*b/2-H); g=size=0.
        for l,r,tl,tr in rows:
            k=kind((l,r,tl,tr))
            if k=="f": e=b*((l+r)/2-(tl+tr)/2)
            elif k=="w": e=(-l*ph*(hi+lo)/hi) if r==inf else (r*ph*(hi+lo)/lo)
            elif k=="u": e=-(l-tl)*ph*(hi+lo)/hi
            else: e=(r-tr)*ph*(hi+lo)/lo
            g+=e; size+=abs(e)
        if g>1e-8*size: return "maximum",B,"slope"
    return "compare",B,wh
