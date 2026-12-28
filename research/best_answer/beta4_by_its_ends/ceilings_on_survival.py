import sys,warnings,time;warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
np.seterr(all="ignore")
from scipy.stats import chi2
from surpyval.univariate.parametric import _beta4_region as B
from ceilings_cells import Cells
from ceilings_curve import Curve
i,k,N=map(int,sys.argv[1:4]);tot={}
def shape_range(R,y,n,turn,box):
    C=Cells(np.sort(1-y if turn else y),np.ones(n)); p=R.points[...,1 if turn else 0]; p=[float(p.min()),float(p.max())]; out=[];cnt=0
    for sg,A in((-1,p[0]),(1,p[1])):
        for f in(1.05,1.2,2.,8.):
            res,done,_,_=C.run(A*f**sg,box,R.level);cnt+=done
            if res=="shown": out.append(np.log(A*f**sg));break
        else: return None,cnt
    return tuple(out),cnt
for s in range(i,N,k):
    r=np.random.default_rng([2522,s]);n=int(r.integers(5,41));r.integers(-6,7);p,q=10**r.uniform(.05,.9,2)
    x=2+8*r.beta(p,q,n);h=int(r.integers(4));fx=[{},{"a":2.},{"b":10.},{"a":2.,"b":10.}][h]
    try:m=sp.Beta4.fit(x,**({"fixed":fx} if fx else {}))
    except Exception:continue
    if m.maximum=="no finite maximum":continue
    c=float(chi2.isf(float(r.choice([.2,.1,.05,.01])),1)); t0=time.time(); got=B._made(m,c)
    if got is None or not got[0].ok: continue
    R=got[0]; tq=time.time()-t0; y=np.sort((x-x.min())/np.ptp(x)); at=float(np.quantile(y,r.choice([.1,.3,.5,.7,.9])))
    if not 0<at<1: continue
    g=B._log_odds(at); box=[R.box[j] if j+2 not in R.held else (R.at[j+2],)*2 for j in(0,1)]; g0=float(g(R.sample.params(R.at)))
    ranges={}
    for sg in(-1.,1.):
        U=R.extreme(g,sg)
        if U is None: res="no place";done=0;hist=[];t1=0;at_=None
        else:
            g1=float(g(R.sample.params(U)));G=g1+1e-6*(g1-g0);t1=time.time()
            for turn in((0,1) if G>0 else(1,0)):   # the smaller tail first
                bx=box[::-1] if turn else box
                if turn not in ranges: ranges[turn]=shape_range(R,y,n,turn,bx)
                if ranges[turn][0] is None: res="no range";done=0;hist=[];at_=None;continue
                F=1/(1+np.exp(G if not turn else -G)); C=Curve(np.sort(1-y) if turn else y,np.ones(n),1-at if turn else at,F)
                res,done,hist,at_=C.run([*bx,ranges[turn][0]],R.level,most=int(sys.argv[4]))
                if res in("shown","above"):break
            t1=time.time()-t1
        tot[res]=tot.get(res,0)+1
        print(s,n,h,round(c,2),"at%.2f"%at,sg,res,done,"%.2fs of %.2f"%(t1,tq),hist, "" if res in("shown","no place","no range") else (at_,np.log(U) if 0 else U),flush=True)
print(tot)
