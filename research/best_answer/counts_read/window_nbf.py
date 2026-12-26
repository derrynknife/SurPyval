# NegativeBinomial in windows: is a "proven" fit the highest? a likelihood of its own (scipy's nbinom), searched from many starts and along the edges; and the log-likelihood's error against its allowance in 50 digits
import numpy as np,mpmath as mp,surpyval as sp,sys,time,warnings
from scipy.stats import nbinom,poisson
from scipy.optimize import minimize
from surpyval.univariate.parametric import _negative_binomial_windows as W
warnings.simplefilter('ignore'); np.seterr(all='ignore'); T0=time.time(); b=int(sys.argv[1]); s=b; cnt={}; bad=[]; ratio=[]; mp.mp.dps=50
while time.time()-T0<50:
    s+=1; rng=np.random.default_rng([91,s]); N=int(rng.choice([3,6,15,40])); r0=10**rng.uniform(-1,1.5); p0=rng.uniform(.05,.8); y=rng.negative_binomial(r0,p0,N)+1
    tl=np.where(rng.random(N)<.5,np.minimum(rng.integers(0,8,N),y-1),0); tr=np.where(rng.random(N)<rng.choice([0,.5,1]),y+rng.integers(0,12,N),np.inf); c=rng.choice([0,0,1,-1],N)
    c=np.where((c==1)&(y>=tr),0,c); c=np.where((c==-1)&(y<=tl),0,c); n=rng.integers(1,6,N)
    try: D=sp.SurpyvalData(y.astype(float),c,n,tl=tl.astype(float),tr=tr); R=W._sets(D); g=W.gathers(D)
    except Exception as e: cnt['data '+str(e)[:40]]=cnt.get('data '+str(e)[:40],0)+1; continue
    f,l,lo,hi,w=R; says=(f>lo)|(l<hi)
    if not says.any(): continue
    f,l,lo,hi,w=(v[says] for v in R)
    def ll(r,p):
        P=lambda a,bb:np.where(a>nbinom.mean(r,p),nbinom.sf(a-1,r,p)-np.where(np.isinf(bb),0,nbinom.sf(np.where(np.isinf(bb),0,bb),r,p)),np.where(np.isinf(bb),1,nbinom.cdf(np.where(np.isinf(bb),0,bb),r,p))-nbinom.cdf(a-1,r,p))
        t=np.where(f==l,nbinom.logpmf(f,r,p),np.log(P(f,l)))-np.log(P(lo,hi)); return np.sum(w*t)
    try: m=sp.NegativeBinomial.fit(y.astype(float),c=c,n=n,tl=tl.astype(float),tr=tr)
    except Exception as e: k='refused, one end takes all' if g else 'refused, '+type(e).__name__; cnt[k]=cnt.get(k,0)+1; continue
    if g: bad.append(('fitted though Theorem 16',s,m.maximum)); 
    st=m.maximum_check().status; k='%s | exists %s'%(st,m.maximum_exists); cnt[k]=cnt.get(k,0)+1; at=ll(*m.params); best=at
    fn=lambda q:-np.nan_to_num(ll(np.exp(q[0]),1/(1+np.exp(-q[1]))),nan=-1e300,neginf=-1e300,posinf=-1e300)
    for q0 in [(np.log(m.params[0]),np.log(m.params[1]/(1-m.params[1])))]+[tuple(rng.uniform((-4,-4),(5,3))) for _ in range(5)]:
        o=minimize(fn,q0,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-9,maxiter=500)); 
        if abs(o.x[0])<12 and o.x[1]>-14 and -o.fun>best: best=-o.fun
    if st=='proven' and best>at+1.5e-6: bad.append(('proven, but better by',best-at,s))
    if st=='proven' and m.maximum_exists is not True: cnt['proven but exists '+str(m.maximum_exists)]=cnt.get('proven but exists '+str(m.maximum_exists),0)+1
    if len(f)<16:
        rows=W._Rows(*R); u=rng.uniform(-6,6); v=-10**rng.uniform(-2,1); a,q=mp.exp(mp.mpf(u)),mp.exp(mp.mpf(v))
        def S(e,i,j):
            t=mp.mpf(1); tot=mp.mpf(0); yy=e
            while yy<=j:
                if yy>=i: tot+=t
                x=(a+q*yy)/(yy+1); t*=x; yy+=1
                if yy>i and max(x,q)<1 and np.isinf(j) and t/(1-max(x,q))<tot*mp.mpf(10)**-25: break
                if yy>30000: return None
            return tot
        try:
            tot=sum(float(ww)*(mp.log(S(int(e),int(i),j))-mp.log(S(int(e),int(e),d))) for i,j,e,d,ww in zip(f,l,lo,hi,w)); val,off=rows.at(np.array([u]),np.array([v])); ratio.append((float(abs(mp.mpf(val[0])-tot)/off[0]),float(off[0]),s))
        except TypeError: pass
print(b,'to',s,cnt); print('  wrong:',bad[:8],len(bad)); ratio.sort(reverse=True); print('  log-likelihood error over its allowance, worst',ratio[:3],'of',len(ratio),'beyond',sum(x[0]>1 for x in ratio))
