"""Data of several causes in windows: what the fit says, beside my own reading of Theorem 25"""
import numpy as np,surpyval as sp,warnings,sys,time,json
from surpyval.univariate.competing_risks import ParametricCompetingRisks as P
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter('ignore'); np.seterr(all='ignore')
LOG=['Weibull','LogNormal','LogLogistic']; AGE=['Normal','Logistic','Gumbel','GumbelLEV']; MOV=LOG+AGE+['Gamma','BirnbaumSaunders','InverseGaussian','Gompertz','Exponential','Rayleigh','ExpoWeibull']
T=time.time(); part=int(sys.argv[1])
for s in range(part,100000,2):
    if time.time()-T>float(sys.argv[3]): break
    r=np.random.default_rng([2525,s]); K=int(r.choice([1,2,3],p=[.2,.6,.2])); lab='abd'[:K]
    fam=[LOG,AGE,MOV][int(r.choice(3,p=[.35,.2,.45]))]; d=[str(r.choice(fam)) for _ in lab]; n=int(r.integers(K,9))
    e=list(lab)+[str(r.choice(list(lab))) if r.random()<.8 else None for _ in range(n-K)]; tau=float(r.integers(2,8)); kind=int(r.integers(4)); real=all(q in AGE for q in d)
    x=[];c=[]
    for i in range(n):
        if kind==0: lo,hi=0.,tau                         # one look
        elif kind==1: lo,hi=float(r.integers(0,int(tau)+1)),tau+float(r.integers(0,3))+ (0 if r.random()<.5 else .5)
        elif kind==2: lo=float(r.integers(0,7)); hi=lo+float(r.integers(1,5))
        else: lo,hi=(0.,tau) if r.random()<.8 else (0.,tau+1)
        if hi<=lo: hi=lo+1
        left=(lo==0); x.append([hi,hi] if left and r.random()<1 else [lo,hi]); c.append(-1 if left else 2)
    m=int(r.integers(0,4)); 
    for _ in range(m):
        q=tau if (kind in(0,3) and r.random()<.85) else float(r.integers(1,8)); x.append([q,q]);c.append(1);e.append(None)
    x=np.array(x);c=np.array(c); w=r.integers(1,4,len(c)); start=-np.inf if real else 0.
    kw=dict(tl=1.) if r.random()<.08 and np.all(x>1) else {}
    # my own reading
    lo=np.where(c==-1,start,x[:,0]); hi=x[:,1]; F=c!=1; mine=None
    if not kw:
        one=all(q in LOG for q in d) or real
        if one and lo.max()<hi[F].min(): mine='none'
        elif np.all(c[F]==-1) and np.all(hi[F]==hi[F][0]):
            if F.all(): mine='none'
            elif np.all(x[~F,0]==hi[F][0]): mine='many' if not all(q in('Exponential','Rayleigh') for q in d) else None
    t=time.time()
    try: M=P.fit(x,e,c=c,n=w,dist=dict(zip(lab,[getattr(sp,q) for q in d])),**kw); out='fit '+str(M.maximum); ll=float(M.neg_ll())
    except NoFiniteMaximumError as q: out='none'; ll=str(q)
    except Exception as q: out=type(q).__name__; ll=str(q)[:150]
    open(sys.argv[2],'a').write(json.dumps(dict(s=s,d=d,x=x.tolist(),c=c.tolist(),e=e,n=w.tolist(),kw=bool(kw),mine=mine,out=out,ll=ll,t=round(time.time()-t,2)))+'\n')
