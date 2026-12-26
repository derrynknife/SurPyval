"""T / f again with arb, from the definitions (own integrals, no by-parts form, no grid): whole boxes."""
import json,sys,random
from flint import arb,acb,ctx
import numpy as np
ctx.prec=80
A=lambda x:arb(float(x)); B=lambda a,b:A(a).union(A(b))
def ph2(u):
    """(e^u - 1 - u)/u^2 for balls, 0 included: a power series, |u| <= 9."""
    s=arb(0);p=arb(1);d=arb(2)
    for j in range(80): s+=p/d; p=p*u; d*=j+3
    return s+arb(0,1e-20)
def pq(e,z):
    P=z*z*ph2(e*z); Q=z*(1+e*z*ph2(e*z)); return P,Q
def ints(e,q):
    """int_{-11.5}^q and int_q^8 of P^n f, by cells: Taylor-free, by arb's own integrator, e exact."""
    e=acb(e)
    def F(n):
        def f(z,_):
            u=e*z; s=acb(0);p=acb(1);d=arb(2)
            for j in range(60): s+=p/d; p=p*u; d*=j+3
            P=z*z*s; return P**n*(-P).exp()
        return f
    return [acb.integral(F(n),-11,acb(q),rel_tol=arb(2)**-50,abs_tol=arb(2)**-50).real for n in range(3)],[acb.integral(F(n),acb(q),7,rel_tol=arb(2)**-50,abs_tol=arb(2)**-50).real for n in range(3)]
def el(e):
    if float(e)==0: return arb(1)/2,arb(1)/2
    k=1/e**2; return k*(k.log()-acb(k).digamma().real),k**2*acb(k).polygamma(1).real-k
def root(e,sg):
    lam=e*sg; lo,hi=arb(0),2*lam+1
    f=lambda x:x/(1-(-x).exp())-1-lam
    a,b=1e-30,float(hi.upper())+1
    for _ in range(200):
        m=(a+b)/2
        if float(f(A(m)).mid())>0: b=m
        else: a=m
    x0=A(a); t0=(-x0).exp(); N0=(1-t0)/e; m0=1-sg*t0/N0; l,S=el(e); k=1/e**2
    a_=(sg**2+S-m0**2/5)/(l+k*(1/t0-1+t0.log())); return a_,a_*N0/t0
def T(e,sg,q,a=None,b=None):
    """T / f(q) and T / f(q)^2 at a point, by the page's first definition: tails cut at -11 and 7 with their size."""
    e,sg,q=A(e),A(sg),A(q); l,S=el(e)
    if a is None: a,b=root(e,sg) if float(sg)>=.6 else (A(0),A(0))
    # means over z > q of E and omega^2 by one integral each
    ea=acb(e)
    def PQ(z):
        u=ea*z; s=acb(0);p=acb(1);d=arb(2)
        for j in range(60): s+=p/d; p=p*u; d*=j+3
        return z*z*s,z*(1+u*s)
    def f(kind):
        def g(z,_):
            P,Q=PQ(z); om=P-l+sg*Q; E=sg**2+S+a*(P-l)+b*Q
            return {0:acb(1),1:om,2:om*om-E}[kind]*(-P).exp()
        return g
    I0,I1,I2=[acb.integral(f(j),acb(q),9 if float(e)<.35 else 7,rel_tol=arb(2)**-45,abs_tol=arb(2)**-60).real for j in range(3)]
    al=acb.integral(f(0),-13,acb(q),rel_tol=arb(2)**-45,abs_tol=arb(2)**-60).real+I0
    P=pq(e,q)[0]; fq=(-P).exp()
    # A_q S^2 = -S int(om^2-E) + (int om)^2
    t=I0*(-I2)+I1**2
    return float((t/(al*fq)).mid()),float((t/fq**2).mid())
if __name__=="__main__":
    sys.path.insert(0,"."); import large_shapes as L, middle as M
    from ball import I
    part=int(sys.argv[1]); rng=random.Random(500+part); rows=[]
    for line in open("rec_large.jsonl"):
        j,bad,nan,neg,res,rec=json.loads(line); rows+= [r+[j[0]] for r in rec if r]
    rows=[r for i,r in enumerate(rows) if i%4==part]
    ab={(u,v):(a,b) for u,v,a,b in L.PIECES}
    viol=0; low=9e9; n=0; over=0
    for r in rows:
        fl,kind,e0,e1,s0,s1,z,h,a0,a1,b0,b1,j0=r
        for i in range(3):
            e=[e0,e1,rng.uniform(e0,e1)][i]; s=[s0,s1,rng.uniform(s0,s1)][rng.randrange(3)]; q=z+[0,h,rng.uniform(0,h)][rng.randrange(3)]
            if e==0: e=1e-3*0+max(e1*1e-3,1e-6)
            aa=(None,None) if s0>=.6 else (A(a0),A(b0))
            t=T(e,s,q,*aa); t=t[0] if kind=="low" else t[1]; n+=1; viol+=not t>0; over+=(q==z and not t>=fl*.999999); low=min(low,t)
    print(part,"boxes",len(rows),"points",n,"T not above 0:",viol,"below the script's floor:",over,"least",low,flush=True)
