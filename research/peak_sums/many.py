"""Data sets made to have several peaks: weights from a linear programme, then shaken and rounded."""
from make import *
from scipy.optimize import linprog
import os
os.environ["OMP_NUM_THREADS"]="1"
def lik(rows,a,b):
    L,X,R,by=rows
    with np.errstate(all="ignore"):
        H=lambda t:(t/a)**b; Hl,Hx,Hr=H(L),H(X),np.where(np.isinf(R),inf,H(np.where(np.isinf(R),1,R)))
        g=lambda u,v:-u+np.log(-np.expm1(-(v-u)))
        return np.where(by,g(Hl,Hx),g(Hx,Hr))-g(Hl,Hr)
def lp(r):
    m=int(r.integers(2,6)); sh=np.sort(np.exp(np.cumsum(r.uniform(.55,1.3,m))-1.3)); P=[(float(np.exp(r.normal(1.6,.25))),float(s)) for s in sh]
    ages=np.sort(np.exp(r.uniform(-.5,3.2,9))).round(2); rows=[(b,l,x,e) for l in [0,*ages] for e in [*ages,inf] for x in ages if l<x<e for b in (True,False)]
    rw=(np.array([q[1] for q in rows]),np.array([q[2] for q in rows]),np.array([q[3] for q in rows]),np.array([q[0] for q in rows]))
    at=lambda p:lik(rw,*p); h=1e-5
    A=[]; 
    for a,b in P: A+=[(at((a*np.exp(h),b))-at((a*np.exp(-h),b)))/2/h,(at((a,b*np.exp(h)))-at((a,b*np.exp(-h))))/2/h]
    A=np.array(A+[np.ones(len(rows))]); beq=np.r_[np.zeros(2*m),1000.]
    ub,k=[],[]
    for a,b in P:
        for rad in (.08,.2):
            for th in np.arange(0,2*np.pi,np.pi/6): ub.append(at((a*np.exp(rad*np.cos(th)/b),b*np.exp(rad*np.sin(th))))-at((a,b))); k.append(rad**2)
    ub=np.array(ub)
    if not np.isfinite(ub).all(): return None
    q=linprog(np.r_[np.zeros(len(rows)),-1.],A_ub=np.c_[ub,k],b_ub=np.zeros(len(ub)),A_eq=np.c_[A,np.zeros(len(A))],b_eq=beq,bounds=[(0,None)]*len(rows)+[(None,1e4)],method="highs")
    if q.x is None or q.fun>-1e-3: return None
    n=q.x[:-1]*np.exp(r.normal(0,r.choice([.01,.05,.2]),len(rows))); n=np.round(n*float(r.choice([1,10,100]))).astype(int); s=n>0
    d=dict(x=rw[1][s].tolist(),c=np.where(rw[3][s],-1,1).tolist(),n=n[s].tolist(),tl=rw[0][s].tolist(),tr=rw[2][s].tolist())
    return d
def job2(seed):
    r=np.random.default_rng(50000+seed); d=None
    while d is None: d=lp(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t=time.perf_counter(); m=sp.Weibull.fit(**d); t1=time.perf_counter(); q=m.solution.count_optima(); t2=time.perf_counter()
            return seed,d,m.maximum,(q.how,q.number),[tuple(m.params)]+[tuple(p.params) for p in m.other_peaks],t1-t,t2-t1
        except Exception as e: return seed,d,type(e).__name__,(str(e)[:80],None),[],0,0
if __name__=="__main__":
    with Pool(4) as P: R=P.map(job2,range(int(sys.argv[1]),int(sys.argv[2])),chunksize=2)
    pickle.dump(R,open(f"many_{sys.argv[1]}.pkl","wb")); print(Counter((x[2],x[3][0][:40],x[3][1]) for x in R)); print("median count time",np.median([x[6] for x in R if x[3][0]=="exactly"]),"rows",np.median([len(x[1]["x"]) for x in R]))
