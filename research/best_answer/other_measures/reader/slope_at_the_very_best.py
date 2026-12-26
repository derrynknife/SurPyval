# the bound of Theorem 15 by itself: against the slope of the piece's ceiling at the exact best limit law, 40 digits
import sys,time,numpy as np,mpmath as mp,surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as s
mp.mp.dps=40; np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); t0=time.time()
M=mp.mpf
def laws(d):
    if d is sp.Weibull: return (lambda z:-mp.expm1(-mp.exp(z)),lambda z:z-mp.exp(z),lambda z:mp.exp(-mp.exp(z)))
    if d is sp.LogNormal: return (mp.ncdf,lambda z:-z*z/2-mp.log(2*mp.pi)/2,lambda z:mp.ncdf(-z))
    return (lambda z:1/(1+mp.exp(-z)),lambda z:-z-2*mp.log(1+mp.exp(-z)),lambda z:1/(1+mp.exp(z)))
n=below=inf=said=0; loose=[]; worst=mp.inf; sayw=0
while time.time()-t0<50:
    d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[n%3]; k=int(rng.integers(4,8)); x=np.sort(np.round(rng.normal(20,4,k),2))
    if len(set(x))<k: continue
    w=np.where(rng.random(k)<.5,rng.integers(1,60,k),1); w[0]=1; c=np.where(rng.random(k)<.2,rng.choice([-1,1],k),0); c[0]=0
    r=s.spacings_of(x,c,w)
    if o._no_answer(r) is not None: continue
    ov=o._Offsets(d,r); f=float(rng.choice([.5,.8,.9,.95])); b=ov.best_at(1.,ov.start(1.))
    if b is None: continue
    n+=1; P=ov.piece(1.,f)
    try: got=ov.slope_at_the_best(P,b[2])
    except np.linalg.LinAlgError: continue
    if not np.isfinite(got): inf+=1; continue
    F,lf,Sv=laws(d)
    def dot(row,v): return sum(M(float(q))*u for q,u in zip(row,v))
    # limit laws' measure at t=0, own code
    def V(a,b_,t,up=None):
        v=(a,b_,t); tot=M(0)
        for i in range(len(P.width)):
            z=dot((P.high if up and up[0][i] else P.low)[i],v); W=dot(P.width[i],v)
            tot+=mp.log(F(z+W)-F(z)) if z+W<0 else mp.log(Sv(z)-Sv(z+W))
        for row,m in zip(P.left,P.n_left): tot+=M(float(m))*mp.log(F(dot(row,v)))
        for row,m in zip(P.right,P.n_right): tot+=M(float(m))*mp.log(Sv(dot(row,v)))
        for i,m in enumerate(P.n_tied):
            z=dot((P.tie_high if up and up[1][i] else P.tie_low)[i],v); tot+=M(float(m))*(lf(z)+mp.log(dot(P.tie_slope[i] if hasattr(P,'tie_slope') else P.slope[i],v)))
        return tot
    try: th=mp.findroot(lambda a,b_:[mp.diff(lambda q:V(q,b_,M(0)),a),mp.diff(lambda q:V(a,q,M(0)),b_)],tuple(map(M,map(float,b[2]))),tol=1e-40)
    except Exception: continue
    v=(th[0],th[1],M(0)); h=M(10)**-15
    up0=[]
    for i in range(len(P.width)):
        z=dot(P.low[i],v); W=dot(P.width[i],v); up0.append(mp.diff(lambda q:mp.log(F(q+W)-F(q)),z)>0)
    up1=[dot(P.tie_low[i],v)<0 for i in range(len(P.n_tied))]
    g=mp.diff(lambda t:V(th[0],th[1],t,(up0,up1)),0)
    gap=M(float(got))-g; worst=min(worst,gap); loose.append(float(gap)); below+=gap<-M('1e-9')*(1+abs(g)); said+=got<-1e-7; sayw+=(got<-1e-7 and g>=0)
print(sys.argv[1],"n",n,"no number",inf,"compared",len(loose),"bound below the true slope",below,"least margin",mp.nstr(worst,3),"median/max margin",np.median(loose),max(loose),"said falls",said,"wrongly",sayw)
