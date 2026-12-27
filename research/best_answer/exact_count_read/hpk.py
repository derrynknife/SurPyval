"""count_optima() beside a dense scan of the curve in 1 number. python hpk.py SEED SECONDS"""
import sys,time,warnings,numpy as np,surpyval as sp,json
from collections import Counter
from scipy.optimize import minimize_scalar
warnings.simplefilter("ignore");np.seterr(all="ignore"); rng=np.random.default_rng([int(sys.argv[1]),1618]);inf=np.inf;C=Counter();T=time.time()
def H(y,b): return np.exp(b*y)/b
def curve(rows,b,logk):
    """log-likelihood at slope b over a grid of log k (own formula, ages on the log or turned)"""
    l,p,q,r,ex,n=rows
    a,e,h=H(l,b),H(p,b),lambda v:np.where(np.isinf(v),inf,H(v,b))
    k=np.exp(logk)[:,None]
    def l1(d): return np.where(d<.7,np.log(-np.expm1(-d)),np.log1p(-np.exp(-d)))
    A=np.where(np.isneginf(l),0,a);P=np.where(np.isneginf(p),0,e);Q,R=h(q),h(r)
    num=np.where(ex,logk[:,None]+b*np.where(ex,p,0)-k*(P-A),-k*(P-A)+np.where(np.isinf(q),0,l1(k*(Q-P))))
    den=np.where(np.isinf(r),0,l1(k*(R-A)))
    return np.sum(n*(num-den),axis=1)
def top(rows,b,mid):
    G=np.linspace(mid-45,mid+30,301); v=curve(rows,b,G); v=np.where(np.isfinite(v),v,-inf); i=int(np.argmax(v)); i=min(max(i,1),299)
    r=minimize_scalar(lambda g:-curve(rows,b,np.array([g]))[0],bounds=(G[i-1],G[i+1]),method="bounded",options=dict(xatol=1e-11)); return max(-r.fun,v[i])
def scan(rows):
    ages=np.concatenate(rows[:4]);ages=ages[np.isfinite(ages)];w=np.ptp(ages) or 1; m=ages.mean(); s=[np.where(np.isfinite(a),(a-m)/w,a) for a in rows[:4]]; s=(*s,rows[4],rows[5])
    B=np.geomspace(1e-4,2e5,1300); v=np.array([top(s,b,np.log(b)-b*0) for b in B]); d=np.diff(v); eps=1e-9*(1+np.abs(v[1:]))
    sg=np.where(d>eps,1,np.where(d<-eps,-1,0)); sg=sg[sg!=0]; return int(np.sum((sg[:-1]>0)&(sg[1:]<0))),B,v
while time.time()-T<float(sys.argv[2]):
    n=int(rng.integers(4,10)); fam=["Weibull","Gumbel","GumbelLEV"][int(rng.integers(3))]
    x=np.round(np.exp(rng.normal(1.5,rng.choice([.3,.8,1.5]),n)),1)+.1 if fam=="Weibull" else np.round(rng.normal(0,rng.choice([1,4]),n),1)
    pos=fam=="Weibull"; g=rng.exponential(rng.choice([.1,1,3]),n)
    tl=np.where(rng.random(n)<.5,np.round(x*rng.uniform(.1,.95,n),2) if pos else np.round(x-g-.05,2),0. if pos else -inf); tr=np.where(rng.random(n)<.5,np.round(x+rng.exponential(rng.choice([.1,1,3]),n)+.05,2),inf)
    c=rng.choice([0,1,-1],n,p=[.4,.35,.25]); cnt=np.where(rng.random(n)<.5,rng.integers(1,5,n),rng.choice([50,1000,20000],n))
    if rng.random()<.15: 
        j=int(rng.integers(n)); c[j]=0; tr[j]=x[j]
    f=getattr(sp,fam); kw=dict(x=x,c=c,n=cnt,tl=tl,tr=tr)
    try: m=f.fit(**kw)
    except ValueError: C["refused"]+=1; continue
    if m.maximum=="no finite maximum": C["no finite"]+=1; continue
    s0=m.solution.status; k=m.solution.count_optima(); none=m._fit_at_none; end=bool(((c==0)&(tr==x)).any())
    try: str(m.solution); m.solution.compare(); m.solution.optima; sp.from_dict(json.loads(json.dumps(m.to_dict()))).solution.compare()
    except Exception as e: C["ERROR",repr(e)[:80]]+=1; print("ERROR",repr(e),fam,{a:np.asarray(b).tolist() for a,b in kw.items()},k,flush=True)
    C[fam,k.how,"at none" if none else "","x==tr" if end else ""]+=1
    if k.how=="exactly" and end and fam=="GumbelLEV": print("COUNTED AT THE END",kw)
    if k.how=="exactly" and "counted" in k.why:
        y=np.log if pos else (lambda v:v); lo=np.where(c==-1,tl,x);hi=np.where(c==1,tr,x); l,p,q,r=[y(np.asarray(v,float)) for v in(tl,lo,hi,tr)]
        if fam=="GumbelLEV": l,p,q,r=-r,-q,-p,-l
        num,B,v=scan((l,p,q,r,c==0,cnt)); C["scan","same" if num==k.number else f"count {k.number} scan {num}"]+=1
        if num!=k.number:
            ages=np.concatenate([l,p,q,r]);ages=ages[np.isfinite(ages)];w=np.ptp(ages) or 1;mm=ages.mean();ss=(*[np.where(np.isfinite(a),(a-mm)/w,a) for a in(l,p,q,r)],c==0,cnt); okk=[]
            for o in m.solution.optima:
                b=w*(o.params[1] if pos else 1/o.params[1]); bb=b*(1+np.linspace(-.02,.02,41)); vv=np.array([top(ss,z,np.log(z)) for z in bb]); jj=int(np.argmax(vv)); okk.append(0<jj<40)
            C["listed are peaks of my curve",tuple(okk),"count",k.number]+=1
            print(okk,fam,k.number,"scan",num,{a:np.asarray(b).tolist() for a,b in kw.items()},m.params,flush=True)
        if none: print("AT NONE",fam,s0,m.maximum,m.params,[o.params.tolist() for o in m.solution.optima],[round(o.below_best,8) for o in m.solution.optima],-m.neg_ll(),k.why[-60:],flush=True)
for q in sorted(C.items(),key=str): print(q)
