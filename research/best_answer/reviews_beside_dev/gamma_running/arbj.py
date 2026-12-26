"""J and Psi again with python-flint's arb, from the page's definitions: the boxes with the least room, and all of a coarse cover."""
import json,sys,random
from flint import arb,acb,ctx
import numpy as np
ctx.prec=100
A=lambda x:arb(float(x)); B=lambda a,b:A(a).union(A(b))
def mom(k,q):
    """The moments of log(X/q) by arb's own integral, k and q exact numbers."""
    top=(1+200/q).log(); c=[]
    for n in range(3):
        v=acb.integral(lambda v,_:v**n*(k*v-q*(v.exp()-1)).exp(),0,acb(top)).real
        c.append(v+arb(0,1e-60))
    return c
def tail_ok(q): return True  # beyond top: exp(k v - 200), below 1e-60
def J(k0,k1,q0,q1):
    a,b=mom(A(k0),A(q1)),mom(A(k1),A(q0)); g=[x.union(y) for x,y in zip(a,b)]
    k,q=B(k0,k1),B(q0,q1); h=1/g[0]; mu=g[1]/g[0]; V=g[2]/g[0]-mu**2
    # psi'(k) k^2 = 1 + k^2 psi'(1 + k), falling in k apart from k^2
    p=arb.polygamma(1+k,1) if False else tri(k0,k1)
    m=k-q+h
    return m*((1+k**2*p)*(k+h)-k**3*V)-k*h*(1+k*mu)**2
def tri(k0,k1):
    f=lambda k:acb(1+A(k)).polygamma(1).real
    return f(k0).union(f(k1))
def cover(f,box,depth=0,mx=7):
    try: v=f(*box); ok=bool(v>0)
    except Exception: ok=False
    if ok: return 1,float(v.lower())
    if depth==mx: return None
    n=len(box)//2; w=[abs(box[2*i+1]-box[2*i]) for i in range(n)]
    if n==3: w=[w[i]/(18,10,.83)[i] for i in range(3)]
    j=int(np.argmax(w)); m=(box[2*j]+box[2*j+1])/2; a=list(box); b=list(box); a[2*j+1]=m; b[2*j]=m
    r=cover(f,a,depth+1,mx),cover(f,b,depth+1,mx)
    return None if None in r else (r[0][0]+r[1][0],min(r[0][1],r[1][1]))
def Psi(x0_,x1_,k0,k1,u0,u1):
    """Straight from the page: x, x0, eps, sigma."""
    x,kap,u=B(x0_,x1_),B(k0,k1),B(u0,u1); X=kap*x
    t=(-x).exp(); nu=1-t; eps=nu*u; k=1/eps**2
    l=k*(k.log()-acb(k).digamma().real) ; S=k**2*acb(k).polygamma(1).real-k
    t0=(-X).exp(); nu0=1-t0; sg=(X/nu0-1)/eps; N0=nu0/eps; m0=1-sg*t0/N0
    a=(sg**2+S-m0**2/5)/(l+k*(1/t0-1+t0.log())); b=a*N0/t0
    N=nu/eps; P=k*(t-1-t.log()); om=P-l-sg*N; E=sg**2+S+a*(P-l)-b*N
    be=sg*t/N-1; de=t/N**2; v=om-be
    return (om**2+be**2)/2+sg*de/N*v-de*v**2/2-E
if __name__=="__main__":
    d=json.load(open("rec_small.json"))
    for key in ("j1","j3"):
        n=0; bad=[]; least=9e9; below=0
        for r in d[key][:int(sys.argv[1])]:
            c=cover(J,r[1:],0,9)
            if c is None: bad.append(r)
            else: n+=c[0]; least=min(least,c[1])
        print(key,"boxes",len(d[key][:int(sys.argv[1])]),"shown again but",len(bad),"pieces",n,"least",least,bad[:2],flush=True)
    # points of the least boxes and random points: is the script's floor below the true value?
    import small_shapes as s, deep as D
    from ball import I
    rng=random.Random(20261226); viol=0; lo=9e9
    for i in range(400):
        k=rng.uniform(0,2); q=1.2*(8/1.2)**rng.random(); f=float(s.j3(I([k]),I([q]))[0]); t=J(k,k,q,q); viol+=not bool(t>f); lo=min(lo,float(t/(1+A(k)**2)))
        k=rng.uniform(0,2); q=.004*300**rng.random(); f=float(s.j1(I([k]),I([q]))[0]); h=1/mom(A(k),A(q))[0]; t=J(k,k,q,q)/(h*(A(k)+h)); viol+=not bool(t>f) ; assert abs(float(t.mid())-f)<1e-3,(k,q,t,f)
    print("800 points: floors above the true value",viol,"least J3/(1+k^2)",lo)
    n=viol=0; worst=9; gap=0
    while n<1500:
        x,kap,u=18*rng.random()**2,10**rng.uniform(-2,1),.83*rng.random()
        ctx.prec=200; t=(-A(x)).exp(); eps=float(((1-t)*A(u)).mid()); X=kap*x
        if eps>.7072 or 3*eps>x or X>12: continue
        sg=float((A(X)/(1-(-A(X)).exp())-1).mid())/eps
        if sg<.6: continue
        n+=1; T=Psi(x,x,kap,kap,u,u); f=float(D.psi(I([x]),I([kap]),I([u]))[0][0]); viol+=not bool(T>f); worst=min(worst,float(T.mid())); gap=max(gap,float((T-f).mid())/(1+abs(f)))
    print("Psi: 1500 points, floors above the true value",viol,"least Psi",worst,"largest gap",gap)
