"""The tables beside arb's integrals, P by its own closed form."""
import random,numpy as np; from flint import arb,acb,ctx; import tables as TB; from ball import I
ctx.prec=120; rng=random.Random(20261228); A=lambda x:arb(float(x)); n=viol=0;w=0
es=[(0.,1e-6),(.1,.1+1e-9),(.25,.25+1e-9),(.45,.45+1e-9),(.7071,.70711),(.3,.301),(.0305,.031)]
for h in (.02,.01):
    e=I(np.array([a for a,b in es]),np.array([b for a,b in es]))
    for st,sg in ((-11.,1),(7.,-1)):
        z,L=TB.table(e,st,0.,h)
        for i,(a,b) in enumerate(es):
            ee=A(rng.uniform(max(a,b/2),b)); c=acb(ee)
            far=(-14. if a<.2 else -60.) if sg>0 else (12. if a<.2 else 8.5)
            for zz in (rng.randrange(len(z)) for _ in range(6)):
                q=float(z[zz])
                for m in range(3):
                    f=(lambda v,_:(v*v/2)**m*(-v*v/2).exp()) if a==0 else (lambda v,_:(((c*v).exp()-1-c*v)/c**2)**m*(-((c*v).exp()-1-c*v)/c**2).exp())
                    lo_,hi_=(far,q) if sg>0 else (q,far)
                    f0=((-A(q)**2/2) if a==0 else -((ee*A(q)).exp()-1-ee*A(q))/ee**2).exp()
                    v=float((acb.integral(f,acb(lo_),acb(hi_),rel_tol=arb(2)**-50,abs_tol=arb(2)**-900).real/f0).mid()); lo,hi=float(L[m].lo[i,zz]),float(L[m].hi[i,zz]); n+=1
                    tol=3e-5 if a==0 else 1e-13; ok=lo*(1-tol)<=v<=hi*(1+tol); viol+=not ok
                    if not ok: print("out",h,a,q,m,lo,v,hi)
print("tables:",n,"integrals, outside",viol)
