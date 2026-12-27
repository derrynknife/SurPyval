"""One row of a pair copula, truncated or in an interval, against the CDF in 800 digits: random windows, strengths, rotations, margins."""
import sys; sys.path.append(sys.argv[1])
import json,warnings,mpmath as mp,numpy as np,surpyval as sp; from surpyval.multivariate import MultivariateSurpyvalData as MV,AMH,Clayton,Frank,Gumbel,Joe; warnings.simplefilter("ignore")
DG=int(sys.argv[5]) if len(sys.argv)>5 else 800; mp.mp.dps=DG; M=mp.mpf
def base(n,t):
    t=M(t); return {"Clayton":lambda u,v:(u**-t+v**-t-1)**(-1/t),"Gumbel":lambda u,v:mp.exp(-(((-mp.log(u))**t+(-mp.log(v))**t)**(1/t))),"Frank":lambda u,v:-mp.log(1+mp.expm1(-t*u)*mp.expm1(-t*v)/mp.expm1(-t))/t,"Joe":lambda u,v:1-((1-u)**t+(1-v)**t-((1-u)*(1-v))**t)**(1/t),"AMH":lambda u,v:u*v/(1-t*(1-u)*(1-v))}[n]
def cdf(n,t,rot):
    c=base(n,t); 
    def C(u,v):
        if u<=0 or v<=0: return M(0)
        if u>=1: return v
        if v>=1: return u
        if rot==0: return c(u,v)
        if rot==180: return u+v-1+c(1-u,1-v)
        if rot==90: return v-c(1-u,v)
        return u-c(u,1-v)
    return C
class W:
    def __init__(s,a,b): s.m=sp.Weibull.from_params([a,b]); s.a,s.b=M(a),M(b)
    def F(s,x): return -mp.expm1(-(M(x)/s.a)**s.b) if x>0 else M(0)
    def f(s,x): z=(M(x)/s.a)**s.b; return s.b/M(x)*z*mp.exp(-z)
    def q(s,lH): return float(s.a*mp.exp(M(lH)/s.b))
class G(W):
    def __init__(s,a,b): s.m=sp.Gompertz.from_params([a,b]); s.a,s.b=M(a),M(b)
    def H(s,x): return s.b/s.a*mp.expm1(s.a*M(x))
    def F(s,x): return -mp.expm1(-s.H(x)) if x>0 else M(0)
    def f(s,x): return s.b*mp.exp(s.a*M(x)-s.H(x))
    def q(s,lH): z=1+s.a/s.b*mp.exp(M(lH)); return float(mp.log(z)/s.a) if z>0 else float(-30/s.a)
class S(W):
    def __init__(s,a,b,p,g): s.m=sp.Weibull.from_params([a,b],**({"lfp_p":p} if p<1 else {}),**({"gamma":g} if g else {})); s.a,s.b,s.p,s.g=M(a),M(b),M(p),M(g)
    def F(s,x): return -s.p*mp.expm1(-((M(x)-s.g)/s.a)**s.b) if x>s.g else M(0)
    def f(s,x): z=((M(x)-s.g)/s.a)**s.b; return s.p*s.b/(M(x)-s.g)*z*mp.exp(-z)
    def q(s,lH): return float(s.g+s.a*mp.exp(M(lH)/s.b))
r=np.random.default_rng(int(sys.argv[2])); out=[]; fams={"Clayton":Clayton,"Gumbel":Gumbel,"Frank":Frank,"Joe":Joe,"AMH":AMH}
def pre(c,m,p,code,w): o=np.ones(1); return c._prepare_dim(m,o*p[0],np.array([code]),o*p[1],o*p[2],o*(w[0] if w[0]>0 else -np.inf),o*w[1])
while len(out)<int(sys.argv[3]):
    n=str(r.choice(list(fams))); t={"Clayton":10**r.uniform(-1.5,1.3),"Gumbel":1+10**r.uniform(-1.5,1.2),"Frank":float(r.choice([-1,1]))*10**r.uniform(-1,1.6),"Joe":1+10**r.uniform(-1.5,1.2),"AMH":r.uniform(-.95,.95)}[n]; rot=int(r.choice([0,0,90,180,270])) if n in("Clayton","Gumbel","Joe") else 0; ms=[]; ws=[]; ps=[]; codes=[int(v) for v in r.choice([0,0,1,-1,2],2)]
    trunc=r.random()<.75
    for d in (0,1):
        m=S(float(10**r.uniform(-1,1)),float(10**r.uniform(-.5,.8)),float(r.choice([1,r.uniform(.2,.9)])),float(r.choice([0,2.]))) if r.random()<.8 else G(float(r.choice([-1,1])*10**r.uniform(-1.5,0)),float(10**r.uniform(-1.5,.3))); ms.append(m)
        lo=m.q(r.choice([r.uniform(-30,-3),r.uniform(-3,1.),r.uniform(1,5.5)])); kind=r.random(); hi=lo*(1+10**r.uniform(-11,.3))
        w=(lo,hi) if kind<.6 else (lo,np.inf) if kind<.75 else (0.,hi) if kind<.85 else (0.,np.inf)
        a,b=(w[0] if w[0]>0 else (lo if kind>.85 or r.random()<.5 else hi/3)),(w[1] if np.isfinite(w[1]) else hi); a=min(a,b*.999999999999) if a>=b else a; s=np.sort(r.random(2)); p=[a+(b-a)*r.random(),a+(b-a)*s[0],a+(b-a)*s[1]]
        ws.append(w if trunc else (0.,np.inf)); ps.append([float(v) for v in p])
    try:
        C=cdf(n,t,rot); box=lambda A,B:C(A[1],B[1])-C(A[0],B[1])-C(A[1],B[0])+C(A[0],B[0]); E=[]; sc=M(1)
        for d in (0,1):
            m,p,k=ms[d],ps[d],codes[d]; F=m.F(p[0])
            if k==0: h=min(F,1-F)*M(10)**-60; E.append((F-h,F+h)); sc*=m.f(p[0])/(2*h)
            else: E.append({1:(F,M(1) if ws[d][1]==np.inf else m.F(ws[d][1])),-1:(m.F(ws[d][0]),F),2:(m.F(p[1]),m.F(p[2]))}[k])
        wh=[tuple(M(1) if v==np.inf else ms[d].F(v) for v in ws[d]) for d in (0,1)]
        if codes[0]==1 and ws[0][1]<np.inf or codes[1]==1 and ws[1][1]<np.inf: pass
        top,bot=box(*E),box(*wh)
        if top<=0 or bot<=0 or min(abs(top),abs(bot))<M(10)**(-DG+150): continue
        ex=float(mp.log(sc*top/bot))
    except (ZeroDivisionError,ValueError,TypeError): continue
    if not abs(ex)<1e6: continue
    c=fams[n] if rot==0 else fams[n].rotated(rot); DD=MV(np.array([[p[0] for p in ps]]),c=np.array([codes]),xl=np.array([[p[1] if q==2 else p[0] for p,q in zip(ps,codes)]]),xr=np.array([[p[2] if q==2 else p[0] for p,q in zip(ps,codes)]]),t=np.array([[[w[0] if w[0]>0 else -np.inf,w[1]] for w in ws]])) if 2 in codes else MV(np.array([[p[0] for p in ps]]),c=np.array([codes]),t=np.array([[[w[0] if w[0]>0 else -np.inf,w[1]] for w in ws]])); dm=[c._prepare_dim(ms[d].m,*DD.dimension(d)) for d in (0,1)]; kn=np.ones(1,bool)
    with np.errstate(all="ignore"): got=float(c._pair_loglik([t],*dm,kn)[0]); plain=got
    sm=["windows" in q for q in dm]; mass=[[float(E[d][1]-E[d][0]) if codes[d] else None,float(wh[d][1]-wh[d][0])] for d in (0,1)]
    out.append([n,t,rot,codes,[type(m).__name__ for m in ms],[[float(m.a),float(m.b),float(getattr(m,'p',1)),float(getattr(m,'g',0))] for m in ms],ps,ws,ex,got,plain,bool(kn[0]),sm,mass]); json.dump(out,open(sys.argv[4],"w"))
