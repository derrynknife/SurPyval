"""psi_far beside Psi; Psi on whole least boxes; the 8 boxes of J1; the tables beside arb's integrals."""
import json,random,numpy as np
from arbj import *; import deep as D, tables as TB
from ball import I
rng=random.Random(20261227); n=viol=0; gap=0
while n<800:
    X=12*rng.random(); r=.1*rng.random()**2+1e-6; x=r*X; u=.83*rng.random(); t=(-A(x)).exp(); eps=float(((1-t)*A(u)).mid())
    if eps>.7072 or 3*eps>x or eps<1e-5: continue
    ctx.prec=300; sg=float((A(X)/(1-(-A(X)).exp())-1).mid())/eps
    if sg<.6: continue
    n+=1; g=sg*u; T=Psi(x,x,X/x,X/x,u,u)*A(u)**4/A(g)**2; f=float(D.psi_far(I([X]),I([r]),I([u]))[0][0]); viol+=not float(T.mid())>=f-1e-13; gap=max(gap,abs(float(T.mid())-f))
print("psi_far: 800 points, floor above",viol,"largest gap",gap,flush=True)
ctx.prec=60
class E: pass
viol=0;w=0
for h in (.02,.01):
    es=[(0.,1e-6),(.1,.1+1e-9),(.25,.25+1e-9),(.45,.45+1e-9),(.7071,.70711),(.3,.301)]
    e=I(np.array([a for a,b in es]),np.array([b for a,b in es]))
    for st,sg in ((-11.,1),(7.,-1)):
        z,L=TB.table(e,st,0.,h)
        for i,(a,b) in enumerate(es):
            for zz in (rng.randrange(len(z)) for _ in range(6)):
                ee=acb(max((a+b)/2,1e-7)); q=float(z[zz])
                def f(m):
                    def g(v,_):
                        u=ee*v
                        s=acb(0);p=acb(1);d=arb(2)
                        for j in range(70): s+=p/d; p=p*u; d*=j+3
                        P=v*v*s; return P**m*(-P).exp()
                    return g
                far=-24. if sg>0 else 12.
                if a>.4 and sg<0: far=8.5
                for m in range(3):
                    v=acb.integral(f(m),far if sg>0 else q,q if sg>0 else far,rel_tol=arb(2)**-45,abs_tol=arb(2)**-150).real/f(m if 0 else 0)(acb(q),0).real
                    v=float(v.mid()); lo,hi=float(L[m].lo[i,zz]),float(L[m].hi[i,zz]); ok=lo*(1-1e-13)<=v<=hi*(1+1e-13); viol+=not ok
                    if not ok: print("out",h,a,q,m,lo,v,hi)
                    if abs(q)<4: w=max(w,(hi-lo)/hi)
print("tables: 432 integrals, outside",viol,"widest",w,flush=True)
d=json.load(open("rec_small.json"))
for r in d["j1"][:40]:
    c=cover(J,r[1:],0,14)
    if c is None: print("J1 not shown",r)
print("40 J1 boxes done",flush=True)
ctx.prec=80
# whole boxes of Psi, where they lie inside the domain
ok=bad=0;pc=0
for r in d["psi"]:
    b=r[1:]
    x1,kk,uu=b[1],b[3],b[5]; phi=lambda x:-np.expm1(-x)/x
    if b[0]<=0 or b[4]<=0 or 3*uu*phi(b[0])>1 or x1*phi(x1)*uu>.70711 or b[0]*b[2]<=0: continue
    c=cover(Psi,b,0,16)
    if c: ok+=1; pc+=c[0]
    else: bad+=1
    if ok+bad>=30: break
print("Psi whole boxes",ok,"not",bad,"pieces",pc)
