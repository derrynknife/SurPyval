"""multistate.rst, Theorems 21 to 23: the package's box, its least information and its ceilings, on random samples of two causes
with windows, against second differences of a likelihood integrated here."""
import warnings, sys, time; import numpy as np; from scipy.integrate import quad
warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks import _shape_ratio_proof as P
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 11); T=dict(tried=0,box=0,proven=0,ranout=0); W=dict(info=np.inf,above=-np.inf,ceil=np.inf,val=0.)
LAWS=[P.SEV,P.NORMAL,P.LOGISTIC]; t0=time.time()
X,Q=np.polynomial.legendre.leggauss(60)
def ell(lik,rows,th):
    b=lik.slopes(th); out=0.
    for i in range(rows.n.size):
        z=lambda k,y: float(lik._a(k,th,np.array([i]))[0])+b[k]*y
        c,l,h,n=rows.cause[i],rows.low[i],rows.high[i],rows.n[i]
        if c<0: out+=n*sum(float(lik.sides[k].law.log_sf(np.array([z(k,l)]))[0][0]) for k in (0,1)); continue
        k,j=int(c),1-int(c)
        if l==h: out+=n*(np.log(b[k])+float(lik.sides[k].law.log_pdf(np.array([z(k,h)]))[0][0])+float(lik.sides[j].law.log_sf(np.array([z(j,h)]))[0][0])); continue
        # integrate in y, from far down where the window opens at the start
        lo=l if np.isfinite(l) else h-90/min(b[k],1.0)/1.0
        e=np.linspace(lo,h,1+ (400 if not np.isfinite(l) else 8)); m,s=(e[1:]+e[:-1])/2,(e[1:]-e[:-1])/2
        y=(m[:,None]+s[:,None]*X).ravel(); w=(s[:,None]*Q).ravel(); a=[float(lik._a(q,th,np.array([i]))[0]) for q in (0,1)]
        v=lik.sides[k].law.log_pdf(a[k]+b[k]*y)[0]+lik.sides[j].law.log_sf(np.minimum(a[j]+b[j]*y,300))[0]; t=v.max()
        out+=n*(np.log(b[k])+t+np.log(w@np.exp(v-t)))
    return out
for s in range(int(sys.argv[1])):
    L=[LAWS[rng.integers(3)] for _ in (0,1)]; N=int(rng.integers(20,60)); tb=np.array([rng.uniform(-.5,.5),rng.uniform(1,3),rng.uniform(-.5,.5),rng.uniform(1,3)])
    lat=[]
    for k in (0,1):
        u=rng.random(N); z={0:np.log(-np.log(u)),1:rng.normal(size=N),2:np.log(u/(1-u))}[[P.SEV,P.NORMAL,P.LOGISTIC].index(L[k])]
        lat.append((z-tb[2*k])/tb[2*k+1])
    y=np.minimum(*lat); cause=(lat[1]<lat[0]).astype(int); low=y.copy(); high=y.copy()
    looks=np.log(np.array([.3,.6,1.,1.5,2.2,3.5])); kind=rng.integers(0,3,N)
    for i in range(N):
        if kind[i]==1:
            j=np.searchsorted(looks,y[i])
            if j==6: low[i]=high[i]=looks[5]; cause[i]=-1
            else: low[i]=looks[j-1] if j else -np.inf; high[i]=looks[j]
        elif kind[i]==2 and rng.random()<.5:
            c=rng.normal(0,.5)
            if y[i]>c: low[i]=high[i]=c; cause[i]=-1
    rows=P.Rows(low,high,cause,np.ones(N),high-low)
    o=np.ones((N,1)); sides=[P.Side(L[0],o,np.zeros(N),np.array([0]),1),P.Side(L[1],o,np.zeros(N),np.array([2]),3)]
    lik=P.Likelihood(rows,sides,4); T["tried"]+=1
    th=tb.copy(); f=lik(th,*P.ITSELF)
    for _ in range(100):
        try: d=np.linalg.solve(f[2]+1e-9*np.eye(4),f[1])
        except Exception: break
        if np.linalg.eigvalsh(f[2]).min()<=0: d=f[1]/np.abs(np.diag(f[2])).max()
        sh=1.
        while sh>1e-8:
            q=th+sh*d
            if q[1]>0 and q[3]>0:
                g=lik(q,*P.ITSELF)
                if g[0]>=f[0]: break
            sh/=2
        else: break
        th,f=q,g
        if np.abs(d).max()<1e-11: break
    W["val"]=max(W["val"],abs(ell(lik,rows,th)-f[0]))
    S=P.inverse_root(f[2])
    if S is None: continue
    R=P._concave_box(lik,th,S)
    if R is not None:
        T["box"]+=1; M,_=P._least_information(lik,th,S,R)
        for _ in range(12):
            q=th+S@(R*(2*rng.random(4)-1)); H=lik(q,*P.ITSELF)[2]; W["info"]=min(W["info"],np.linalg.eigvalsh(S.T@(H-M)@S).min())
    r=th[3]/th[1]
    for a,bb in ((.5,.8),(.95,1.02),(1.2,2.5),(1.,1.)):
        lik.chosen=[None,None]
        for _ in range(6):
            r2=r*rng.uniform(a,bb); q=th+S@rng.normal(size=4)*.7
            if q[1]<=0: continue
            q[3]=r2*q[1]; u=lik(q,r*a,r*bb)[0]; W["ceil"]=min(W["ceil"],u-ell(lik,rows,q))
    try: g=P.shortfall(lik,th)
    except P.RanOut: g=None; T["ranout"]+=1
    if g is not None:
        T["proven"]+=1
        for _ in range(40):
            q=th+S@rng.normal(size=4)*rng.choice([.1,1,3])
            if q[1]>0 and q[3]>0: W["above"]=max(W["above"],lik(q,*P.ITSELF)[0]-f[0]-g)
print(T,W,round(time.time()-t0),"s")
