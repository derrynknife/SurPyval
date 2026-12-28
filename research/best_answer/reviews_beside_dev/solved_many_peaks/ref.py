"""An independent highest log-likelihood of a Weibull (or a Gumbel, a GumbelLEV by their lines) on any rows in any windows: every shape on a fine grid, the best rate at each by bisection of its slope, then the highest humps refined. Written apart from the package. Rows: (p, q, l, r, n), p == q an exact failure; on the line y of the law, on which the cumulative hazard is e^(k + b y)."""
import numpy as np,mpmath as mp
INF=np.inf
def line(law,rows):
    """The rows on the line y: log age, age, or minus the age with the ends exchanged."""
    R=np.array(rows,float)
    if law=="Weibull":
        with np.errstate(divide="ignore"): return np.c_[np.log(R[:,:4]),R[:,4]]
    if law=="Gumbel": return R.copy()              # smallest extreme value: H = e^((x-mu)/sigma)
    return np.c_[-R[:,1],-R[:,0],-R[:,3],-R[:,2],R[:,4]]
def _l1m(z):                                       # log(1-e^-z)
    with np.errstate(all="ignore"): return np.where(z>.7,np.log1p(-np.exp(-z)),np.log(-np.expm1(-z)))
class Curve:
    def __init__(s,law,rows):
        s.Y=line(law,rows); p,q,l,r,n=s.Y.T; f=np.isfinite(s.Y[:,:4]); v=s.Y[:,:4][f]; s.c=(v.max()+v.min())/2; s.w=max((v.max()-v.min()),1e-300); s.p,s.q,s.l,s.r=[(a-s.c)/s.w for a in(p,q,l,r)]; s.n=n; s.ex=(p==q); s.jac=np.sum(n[s.ex])*np.log(s.w)+(np.sum(n[s.ex]*s.Y[s.ex,0]) if law=="Weibull" else 0.)
    def parts(s,b,k):                              # b, k arrays of one shape (m,): the value and the slope in k
        b,k=np.atleast_1d(b)[:,None],np.atleast_1d(k)[:,None]
        fin=lambda c:np.where(np.isfinite(c),c,0.)
        def L(a,c):                                # the log of the hazard over (a, c)
            with np.errstate(all="ignore"):
                sh=np.where(np.isneginf(a)|~np.isfinite(c),0.,np.log(-np.expm1(-b*(fin(c)-fin(a))))); return np.where(np.isposinf(c),INF,np.where(np.isneginf(c)|(a==c),-INF,k+b*fin(c)+sh))
        E=lambda t:np.exp(np.minimum(t,700.))
        def F(t):                                  # log(1-e^-z) and z/(e^z-1), from log z
            z=E(t)
            with np.errstate(all="ignore"): return np.where(np.isposinf(t),0.,np.where(t<-18,t-z/2,_l1m(z))),np.where(np.isposinf(t),0.,np.where(t<-18,1-z/2,np.where(z<700,z/np.expm1(np.minimum(z,700.)),0.)))
        with np.errstate(all="ignore"):
            z0=E(L(s.l,s.p)); z0=np.where(s.p==s.l,0,z0); v=-z0; g=-z0
            v=np.where(s.ex,v+k+b*np.where(s.ex,s.p,0)+np.log(b),v); g=np.where(s.ex,g+1,g)
            u,d=F(L(s.p,np.where(s.ex,INF,s.q))); v=np.where(s.ex,v,v+u); g=np.where(s.ex,g,g+d)
            u,d=F(L(s.l,s.r)); v=v-u; g=g-d
        return (v*s.n).sum(1),(g*s.n).sum(1)
    def best(s,b):                                 # the best k at each b
        b=np.atleast_1d(np.asarray(b,float)); lo=np.full(b.size,-60.)-b/2; hi=np.full(b.size,60.)+b/2+np.log1p(1/b)
        for _ in range(110):
            m=.5*(lo+hi); g=s.parts(b,m)[1]; up=g>0; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        k=.5*(lo+hi); return k,s.parts(b,k)[0]
    def top(s,N=6000,lo=-7,hi=17):                 # over shapes e^lo to e^hi, in units of the spread
        t=np.linspace(lo,hi,N); v=np.concatenate([s.best(np.exp(a))[1] for a in np.array_split(t,max(1,N*len(s.n)//400000))]); v=np.where(np.isnan(v),-INF,v); e=np.r_[-INF,v,-INF]; h=np.flatnonzero((v>=e[:-2])&(v>e[2:])); h=h[np.argsort(-v[h])][:8]; out=[]
        for i in h:
            a,c=t[max(i-1,0)],t[min(i+1,N-1)]
            for _ in range(9): u=np.linspace(a,c,9); f=s.best(np.exp(u))[1]; j=int(np.argmax(f)); a,c=u[max(j-1,0)],u[min(j+1,8)]
            b=np.exp(u[j]); k=float(s.best(b)[0][0]); out.append((float(f[j])-s.jac,b/s.w,k-b*s.c/s.w,i in(0,N-1)))
        return sorted(out,reverse=True)
def exact(law,rows,b,k,dps=50):
    """The log-likelihood at the shape b and the level k of the line, in 50 digits."""
    mp.mp.dps=dps; Y=line(law,rows) if law!="Weibull" else None; b,k=mp.mpf(b),mp.mpf(k); s=mp.mpf(0)
    def y(v): return mp.log(mp.mpf(v)) if law=="Weibull" else mp.mpf(v)
    def lo(z): return mp.mpf(0) if z>5000 else mp.log(-mp.expm1(-z)) if z>0 else mp.mpf(-10)**9
    def ex(t): return mp.mpf(10)**30000 if t>69000 else mp.exp(t)
    def H(v): return mp.mpf(0) if (v==0 if law=="Weibull" else v==-INF) else mp.inf if v==INF else ex(k+b*y(v))
    for row in (rows if law=="Weibull" else Y):
        p,q,l,r,n=map(float,row); h0=H(l); 
        if p==q: v=k+b*y(p)+mp.log(b)-(H(p)-h0)-(y(p) if law=="Weibull" else 0)
        else: z=H(q)-H(p); v=-(H(p)-h0)+(lo(z) if q!=INF else 0)
        if r!=INF: v-=lo(H(r)-h0)
        s+=mp.mpf(n)*v
    return s
def level(law,params):
    a,c=map(mp.mpf,map(float,params[:2]))
    return (c,-c*mp.log(a)) if law=="Weibull" else (1/c,-a/c) if law=="Gumbel" else (1/c,a/c)
