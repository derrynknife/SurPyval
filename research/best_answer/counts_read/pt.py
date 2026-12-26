import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy import special as sc
from scipy.optimize import minimize
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter('ignore'); np.seterr(all='ignore')
F,seed0,lim=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
def F0(P,x):
    if F=='Weibull': a,b=P; z=(x/a)**b; return np.log(b/a)+(b-1)*np.log(x/a)-z,-np.expm1(-z)
    if F=='Gamma': a,b=P; return a*np.log(b)+(a-1)*np.log(x)-b*x-sc.gammaln(a),sc.gammainc(a,b*x)
    if F=='LogNormal': m,s=P; z=(np.log(x)-m)/s; return -np.log(x*s)-.5*np.log(2*np.pi)-z*z/2,sc.ndtr(z)
    if F=='Rayleigh': s,=P; z=x*x/(2*s*s); return np.log(x)-2*np.log(s)-z,-np.expm1(-z)
    if F=='InverseGaussian':
        m,l=P; q=np.sqrt(l/x); c=sc.ndtr(q*(x/m-1))+np.exp(2*l/m+sc.log_ndtr(-q*(x/m+1))); return .5*np.log(l/(2*np.pi*x**3))-l*(x-m)**2/(2*m*m*x),c
k=1 if F=='Rayleigh' else 2
def prof(v,x,c,n,tl):  # theta at its best given F0
    P=[v[0] if (F=='LogNormal' and i==0) else np.exp(v[i]) for i in range(k)]
    lf,cf=F0(P,x); ct=np.where(tl>0,F0(P,np.where(tl>0,tl,1.))[1],0)
    r=np.sum(n[c==0]); A=np.sum(n*(cf-ct)); th=r/A; q=np.sum((n*lf)[c==0])+r*np.log(th)-r
    return (q if np.isfinite(q) and A>0 else -1e300),P+[th]
C=collections.Counter(); T=time.time(); s=seed0
while time.time()-T<lim:
    rng=np.random.default_rng([4711,len(F),s]); s+=1
    N=int(rng.choice([2,3,4,6,10,30,200])); unit=10.**rng.uniform(-6,6); cured=rng.uniform(0,.9)
    x=rng.weibull(rng.uniform(.6,4),N); end=rng.uniform(.3,3); c=((x>end)|(rng.random(N)<cured)).astype(int); x=np.where(c==1,end*rng.choice([1,rng.uniform(.2,1)],N),x)
    if rng.random()<.2: x=np.ceil(x*4)/4
    if rng.random()<.12: x=1+x*10.**rng.uniform(-7,-2)
    if c.all(): c[0]=0
    n=rng.integers(1,5,N) if rng.random()<.8 else rng.integers(1,10**int(rng.integers(2,6)),N); x=x*unit
    late=rng.random()<.25; tl=np.where(rng.random(N)<.5,x*rng.uniform(0,.9,N),0) if late else np.zeros(N)
    opt={}; X,CC,NN=x,c,n
    zi=not late and rng.random()<.15
    if zi: X=np.append(x,[0,0]); CC=np.append(c,[0,0]); NN=np.append(n,[1,2])
    D=sp.PromotionTime(getattr(sp,F)); st=None
    try: m=D.fit(X,CC,NN,**({'tl':tl} if late else {}),**({'zi':True} if zi else {}))
    except NoFiniteMaximumError as e: st='REF'; msg=str(e)
    except Exception as e: C['error '+type(e).__name__+str(e)[:60]]+=1; continue
    mid=np.median(x); starts=[]
    if st is None:
        P=[float(q) for q in m.params]; starts=[np.array([P[i] if(F=='LogNormal' and i==0) else np.log(P[i]) for i in range(k)])]; at=prof(starts[0],x,c,n,tl)[0]
    g=[]
    for _ in range(60):
        a=np.log(mid)+rng.normal(0,2)
        if F in('Weibull','LogNormal'): v=[a,rng.normal(0,1.2)]
        elif F=='Gamma': q=rng.normal(.5,1.2); v=[q,q-a]
        elif F=='Rayleigh': v=[a]
        else: v=[a,a+rng.normal(0,2)]
        g.append(np.array(v))
    f=lambda v:-prof(v,x,c,n,tl)[0]
    g.sort(key=f); best=np.inf; bv=None
    for v in starts+g[:4]:
        for _ in range(2): q=minimize(f,v,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-11,maxiter=500)); v=q.x
        if q.fun<best: best,bv=q.fun,v
    best=-best; Pb=prof(bv,x,c,n,tl)[1]; tol=1e-6+1e-9*abs(best)+1e-10*n.sum(); tag=(F,s-1,'N',N,'n',int(n.sum()),'late',late,'zi',zi)
    if st=='REF':
        C['refused']+=1
        # interior? the likelihood along the best theta must keep rising: theta at the best
        if Pb[-1]<1e3 and np.ptp(x[c==0])>0: 
            from_far=-minimize(f,bv,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13,maxiter=3000)).fun
            print('REFUSED, theta moderate',tag,'best',best,Pb,from_far,msg[:260])
    else:
        C[(m.maximum,m.maximum_exists,'late' if late else '')]+=1
        if not zi and abs(at-(-m.neg_ll()))>1e-6+1e-9*abs(at): print('  theta not at best / lldiff',tag,at,-m.neg_ll(),m.maximum)
        if m.maximum=='verified' and best>at+tol: print('*** FALSE VERIFIED',tag,P,at,Pb,best,m.maximum_gap)
        if m.maximum_exists and Pb[-1]>1e8 and best>at+tol: print('*** exists but runs off?',tag,P,at,Pb,best)
        if m.maximum!='verified': print('  ',m.maximum,m.maximum_exists,tag,P,at,'best',Pb,best)
print(F,s-seed0,'samples',dict(C))
