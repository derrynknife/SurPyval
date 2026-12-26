"""Whole boxes of large_shapes.py again with arb: integrals of P^n Q^m f by arb's integrator with e a ball,
q a ball over the whole step, no grid, no trapezoid rule, no loss term, no integration by parts."""
import json,sys,time
from flint import arb,acb,ctx
ctx.prec=70
A=lambda x:arb(float(x)); B=lambda a,b:A(a).union(A(b)); tol=arb(2)**-40
def PQf(e,small):
    def g(z):
        u=e*z
        if small:
            s=acb(0);p=acb(1);d=arb(2)
            for j in range(24): s+=p/d; p=p*u; d*=j+3
            s+=acb(arb(0,1e-12)) if True else 0     # |u| <= 1.6: the rest is below 1.6^24/26!
            return z*z*s,z*(1+u*s)
        x=u.exp()-1; return (x-u)/e**2,x/e
    return g
NM=((0,0),(1,0),(2,0),(0,1),(1,1),(0,2))
def ell(e0,e1):
    e2=B(e0,e1)**2; r=arb(0).union(e2**3)
    return arb(1)/2+e2/12-r/120, arb(1)/2+e2/6-r/30
def T(kind,e0,e1,s0,s1,q0,q1,a,b):
    small=e1<=.1205; e=acb(B(e0,e1)); g=PQf(e,small); s=B(s0,s1); l,S=ell(e0,e1); qm=A((q0+q1)/2); q=B(q0,q1)
    end=(-13 if small else -16 if e0<.3 else -40) if kind=="low" else (9 if e1<.35 else 7)
    J=[]
    for n,m in NM:
        def f(z,_):
            P,Q=g(z); return P**n*Q**m*(-P).exp()
        lo,hi=(A(end),qm) if kind=="low" else (qm,A(end))
        v=acb.integral(f,acb(lo),acb(hi),rel_tol=tol,abs_tol=tol*1e-3).real+arb(0,1e-13)
        J.append(v+(q-qm)*f(acb(q),0).real*(1 if kind=="low" else -1))
    j00,j10,j20,j01,j11,j02=J
    w=(j10-l*j00)+s*j01                                   # int omega f on this side
    W=(j20-2*l*j10+l*l*j00)+2*s*(j11-l*j01)+s*s*j02       # int omega^2 f
    En=(s*s+S-a*l)*j00+a*j10+b*j01
    P,_=g(acb(q)); fq=(-P.real).exp()
    if kind=="high": return (j00*(En-W)+w*w)/fq**2
    k=B(e0,e1)**2; r=k**3
    M=(2*arb.pi()).sqrt()*(k/12-arb(0).union(r)/360).exp()
    return ((M-j00)*(W-En)+w*w)/(M*fq)
def cover(r,d=0,mx=14):
    kind,e0,e1,s0,s1,q0,q1,a,b,own=r
    aa,bb=own(e0,e1,s0,s1) if own else (a,b)
    try: v=T(kind,e0,e1,s0,s1,q0,q1,aa,bb); ok=bool(v>0)
    except (ZeroDivisionError,ValueError): ok=False
    if ok: return 1
    if d==mx: return None
    w=[(e1-e0)/1e-3*2,(s1-s0)/max(.02,.02*abs(s0))*2,(q1-q0)/.02]; j=w.index(max(w)); n=0
    x=[e0,e1,s0,s1,q0,q1]; m=(x[2*j]+x[2*j+1])/2
    for h in (0,1):
        y=list(x); y[2*j+1-h]=m; c=cover((kind,*y,a,b,own),d+1,mx)
        if c is None: return None
        n+=c
    return n
def own(e0,e1,s0,s1):
    e,s=B(e0,e1),B(s0,s1); lam=e*s
    def x0(L,up):
        a,b=0.,2*float(L.upper())+1
        for _ in range(60):
            m=(a+b)/2; X=A(m); g=X/(1-(-X).exp())-1-L if m>0 else -L
            if bool(g>0): b=m
            elif bool(g<0): a=m
            else: break
        return b if up else a
    X=B(x0(A(e0)*A(s0),0),x0(A(e1)*A(s1),1))
    def p(X,n):
        if abs(float(X.mid()))>8: return (X.exp()-1)/X if n==1 else (X.exp()-1-X)/X**2
        t=arb(0);q=arb(1);d=arb(1 if n==1 else 2)
        N=90
        for j in range(N): t+=q/d; q*=X; d*=j+n+1
        return t+arb(0,1e-15)*(1+X.exp())
    lo,hi=A(float(X.lower())),A(float(X.upper()))
    p1=p(lo,1).union(p(hi,1)); p2=p(lo,2).union(p(hi,2))
    q1=lambda y: p(-y,2)/p(-y,1)
    qq=q1(lo).union(q1(hi)); m=1-(q1(lo)/p(lo,1)).union(q1(hi)/p(hi,1)); l,S=ell(e0,e1)
    a=(1+(S-m*m/5)/s**2)/(l/s**2+p2/qq**2); return a,a*s*p1/qq
if __name__=="__main__":
    part,of=int(sys.argv[1]),int(sys.argv[2]); rows=[]
    for line in open("rec_large.jsonl"):
        for r in json.loads(line)[5]:
            if r and r not in rows: rows.append(r)
    rows=rows[part::of]; t0=time.time(); done=[0,0]; bad=[]
    for r in rows:
        fl,kind,e0,e1,s0,s1,z,h,a0,a1,b0,b1=r
        if time.time()-t0>float(sys.argv[3]): break
        c=cover((kind,e0,e1,s0,s1,z,z+h,B(a0,a1),B(b0,b1),own if s0>=.6 else None)); 
        if c is None: bad.append(r)
        else: done[0]+=1; done[1]+=c
    print(part,"boxes",len(rows),"T > 0 on all of",done[0],"in pieces",done[1],"not shown",len(bad),bad[:3],flush=True)
