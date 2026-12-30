"""The same ovals on a LogNormal: only the piece that knows the family is new."""
from ovals import *; from scipy.special import wofz
class LN(D3):
    def __init__(s,d):
        super().__init__(d); x=np.array(d["x"],float); c=np.array(d["c"]); m=len(x); l=np.array(d.get("tl",np.zeros(m)),float); r=np.array(d.get("tr",np.full(m,inf)),float); n=np.array(d.get("n",np.ones(m)),float); T=lambda t:np.where(t<=0,-inf,np.where(np.isinf(t),inf,(np.log(np.where((t>0)&np.isfinite(t),t,1.))-s.mid)/s.S))
        p=np.where(c==-1,l,x); q=np.where(c==1,r,x); e=c==0; whole=(l==0)&np.isinf(r); P=np.r_[p[~e],l[~whole]]; Q=np.r_[q[~e],r[~whole]]; s.rw=np.r_[n[~e],-n[~whole]][:,None]; s.P,s.Q=T(P)[:,None],T(Q)[:,None]; s.X=T(x[e]); s.nx=n[e]
    def all(s,f,b):
        f=np.asarray(f); b=np.asarray(b); hp,hq=np.isfinite(s.P),np.isfinite(s.Q); tp,tq=np.where(hp,s.P,0),np.where(hq,s.Q,0); p,q=f+b*tp,f+b*tq
        Mi=lambda z:np.sqrt(np.pi/2)*wofz(1j*z/np.sqrt(2))   # Mills ratio
        # turn a row round so that its middle is on the right
        flip=np.where(hp&hq,(p+q).real<0,np.where(hq,True,False)); a=np.where(flip,-q,p); c=np.where(flip,-p,q); ha=np.where(flip,hq,hp); hc=np.where(flip,hp,hq)
        neg=a.real<0; ga=np.where(ha,np.exp(-np.where(neg,1,0)*a*a/2)/np.sqrt(2*np.pi),0)
        # D/phi(a): right of 0 by Mills ratios; left of 0 as (1 - tails)/phi(a)
        ec=np.where(hc,np.exp(-(c*c-a*a)/2),0); Ma=Mi(np.where(neg,-a,a)); Mc=Mi(np.where(hc,c,0)); 
        D1=np.where(neg,np.sqrt(2*np.pi)*np.exp(np.where(neg,a*a/2,0))-Ma,Ma)-ec*Mc
        A=np.where(ha,1/D1,0); C=np.where(hc,ec/D1,0)
        lowr,high=np.where(flip,C,A),np.where(flip,A,C)   # phi(p)/D, phi(q)/D
        h1=high-lowr; h2=tq*high-tp*lowr; o=[h1,h2,-q*high+p*lowr-h1**2,-q*tq*high+p*tp*lowr-h1*h2,-q*tq**2*high+p*tp**2*lowr-h2**2]; o=[(s.rw*u).sum(0) for u in o]
        for t,w in zip(s.X,s.nx): z=f+b*t; o[0]=o[0]-w*z; o[1]=o[1]+w/b-w*z*t; o[2]=o[2]-w; o[3]=o[3]-w*t; o[4]=o[4]-w/b**2-w*t*t
        return [None]+o
    def real(s,b,near=None):
        b=np.asarray(b,float); lo,hi=-20.-2*b,20.+2*b
        for _ in range(50): m=.5*(lo+hi); up=s.all(m,b)[1]>0; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        return .5*(lo+hi)
def one(a):
    np.seterr(all="ignore"); warnings.simplefilter("ignore"); kind,seed=a; r=np.random.default_rng([kind,seed,555]); d0=lp(r) if kind==2 else (mixed if kind else groups)(r)
    if d0 is None: return None
    d=LN(d0); x=np.r_[np.linspace(-4,8,1200),np.linspace(8.05,12,80)]; g=d.GG(x)[0]; live=np.flatnonzero(np.isfinite(g)&(np.abs(g)>1e-7*d.tot)); 
    if len(live)<50: return "flat",
    a_,b_=x[live[0]],x[live[-1]]; s=np.sign(g[live]); o=Ovals(d); t=time.perf_counter(); z=np.array(sorted(o.solve(a_,b_))); ms=1e3*(time.perf_counter()-t); top=len(z[(0 if s[0]>0 else 1)::2]); line=int((np.diff(s)!=0).sum())
    try: m=sp.LogNormal.fit(**d0); sr=1+len(m.other_peaks); how=m.solution.count_optima().how
    except Exception as e: sr,how=None,type(e).__name__
    return "ok",(kind,seed),top,len(z),line,sr,how,o.used,ms,o.why[:1]
if __name__=="__main__":
    # first: slopes against differences of a likelihood by scipy
    from scipy.stats import norm
    d0=mixed(np.random.default_rng(3)); d=LN(d0)
    def L(f,b):
        S=0
        for x,c,n,l,u in zip(d0["x"],d0["c"],d0["n"],d0["tl"],d0["tr"]):
            z=lambda t:-inf if t<=0 else inf if np.isinf(t) else f+b*(np.log(t)-d.mid)/d.S; F=lambda p,q:norm.cdf(q)-norm.cdf(p) if p+q<0 else norm.sf(p)-norm.sf(q); S+=n*((np.log(b)+norm.logpdf(z(x))) if c==0 else np.log(F(z(l),z(x)) if c==-1 else F(z(x),z(u))))-n*np.log(F(z(l),z(u)))
        return S
    for f,b in ((.3,1.2),(-.8,.5)): h=1e-5; q=d.all(np.array([f]),np.array([b])); print("slopes",q[1][0],(L(f+h,b)-L(f-h,b))/2/h,q[2][0],(L(f,b+h)-L(f,b-h))/2/h)
    with Pool(2) as P: R=[r for r in P.map(one,[(k,s) for k,n in ((0,40),(1,24),(2,40)) for s in range(n)],chunksize=2) if r]
    K=[r for r in R if r[0]=="ok"]; print(len(R),len(K),"sums = signs on a line",sum(r[3]==r[4] for r in K),"peaks",Counter(r[2] for r in K),"refused",sum(bool(r[9]) for r in K)); print("SurPyval's search against the sums",Counter((r[2],r[5]) for r in K).most_common(12),"how sure",Counter(r[6] for r in K),"ms",np.percentile([r[8] for r in K],[50,95]).round(0))
    for r in [r for r in K if r[3]!=r[4] or r[9]][:6]: print(r)
