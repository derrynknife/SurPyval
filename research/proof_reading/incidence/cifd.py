"""Cumulative incidences against integrals of my own over the log of the age: laws, offsets of 0, shares, hazard ratios, two or three causes."""
import sys; sys.path.append(sys.argv[1])
import json,time,warnings,mpmath as mp,numpy as np,surpyval as sp; mp.mp.dps=30; M=mp.mpf; E=mp.exp
from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR
Phi=lambda z:mp.erfc(-z/mp.sqrt(2))/2
class C:
    """a cause: S(y) of the log age, and pieces for its own integral over a variable v of its own"""
    def __init__(s,law,p,share=1,hr=1): s.law,s.p,s.share,s.hr=law,[M(v) for v in p],M(share),M(hr)
    def F0(s,y):
        a,b=s.p
        if s.law=="Weibull": return -mp.expm1(-E(b*(y-mp.log(a))))
        if s.law=="LogLogistic": return 1/(1+E(-b*(y-mp.log(a))))
        return Phi((y-a)/b)
    def S(s,y): return (1-s.share*s.F0(y))**s.hr
    def y_of(s,v): a,b=s.p; return mp.log(a)+v/b if s.law!="LogNormal" else a+b*v
    def v_of(s,y): a,b=s.p; return b*(y-mp.log(a)) if s.law!="LogNormal" else (y-a)/b
    def f0(s,v): return E(v-E(v)) if s.law=="Weibull" else E(-v)/(1+E(-v))**2 if s.law=="LogLogistic" else mp.npdf(v)
def cif(k,cs,t):
    o=cs[k]; lo=-M(75) if o.law!="LogNormal" else -M(12); hi=M(5) if o.law=="Weibull" else M(75) if o.law=="LogLogistic" else M(12); top=hi if t==np.inf else min(hi,o.v_of(mp.log(M(t))))
    if top<=lo: return M(0)
    pts={lo,top,*[M(q) for q in range(-70,71,10)],*[M(q)/2 for q in range(-8,9)]}
    for c in cs:
        if c is not o:
            for q in (-40,-20,-10,-6,-3,-1,0,1,2,3,6,10,20,40): pts.add(o.v_of(c.y_of(M(q))))
    pts=sorted(q for q in pts if lo<=q<=top); g=lambda v:o.hr*(1-o.share*o.F0(o.y_of(v)))**(o.hr-1)*o.share*o.f0(v)*mp.fprod(c.S(o.y_of(v)) for c in cs if c is not o)
    return mp.quad(g,pts,maxdegree=7)
r=np.random.default_rng(int(sys.argv[2])); out=[]; n0,n1=int(sys.argv[3]),int(sys.argv[4]); wantref=int(sys.argv[6])
for i in range(n1):
    m=int(r.choice([2,2,3])); base=10**r.uniform(-3.7,-.7); spec=[]
    for _ in range(m):
        law=str(r.choice(["Weibull","LogLogistic","LogNormal"])); s=base*10**r.uniform(-.7,.7); sc=10**r.uniform(-3,4); share=float(r.choice([1,1,1,r.uniform(.2,.95)])); hr=float(r.choice([1,1,1,10**r.uniform(-1,1)]))
        spec.append((law,[sc,s] if law!="LogNormal" else [float(np.log(sc)),1/s],share,hr))
    t=float(r.choice([10**r.uniform(-300,-10),10**r.uniform(-9,6),3.,10**r.uniform(10,300),np.inf],p=[.15,.35,.2,.15,.15]))
    if i<n0: continue
    ms=[getattr(sp,l).from_params(p,**({"lfp_p":q} if q!=1 else {}),**({"hr":h} if h!=1 else {})) for l,p,q,h in spec]; pc=PCR.from_fitted(dict(enumerate(ms))); t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); got=[float(pc.cif(t,k)) for k in range(m)]; ff=float(pc.ff(t))
    dt=time.time()-t0; ref=None
    if wantref: cs=[C(*q) for q in spec]; ref=[float(cif(k,cs,t)) for k in range(m)]
    out.append([i,spec,t,got,ff,ref,len(w),dt]); json.dump(out,open(sys.argv[5],"w"))
