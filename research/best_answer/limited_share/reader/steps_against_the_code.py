# seeds fixed first: 20261226
import warnings,itertools,collections,numpy as np,surpyval as sp
from scipy import stats,optimize
from surpyval.univariate.parametric._edge_laws import one_step
from surpyval.univariate.parametric._maximum_exists import failure_ranges
warnings.simplefilter('ignore')
import sys;rng=np.random.default_rng(int(sys.argv[1]))
import time
CD={'Weibull':lambda y:-np.expm1(-np.exp(y)),'Normal':stats.norm.cdf,'Logistic':lambda y:1/(1+np.exp(-y)),'GumbelLEV':lambda y:np.exp(-np.exp(-y))}
def member_best(d,L,R,w):
    f=(lambda v:np.log(v)) if d=='Weibull' else (lambda v:v)
    l=np.where(np.isfinite(L),L,1.0);r=np.where(np.isfinite(R),R,1.0); G=CD[d]
    def nl(q):
        a,lb,s=q;b=np.exp(min(lb,30));p=1/(1+np.exp(-s))
        with np.errstate(all='ignore'):
            hi=np.where(np.isfinite(R),p*G(b*(f(r)-a)),1.0);lo=np.where(np.isfinite(L),p*G(b*(f(l)-a)),0.0)
            v=-np.sum(w*np.log(hi-lo))
        return v if np.isfinite(v) else 1e9
    ages=f(np.unique(np.r_[l,r]))
    best=None
    for a in np.r_[ages,ages.mean()]:
        for lb in(0.,2.):
            r_=optimize.minimize(nl,[a,lb,0.],method='Nelder-Mead',options=dict(maxiter=700))
            if best is None or r_.fun<best.fun:best=r_
    return -best.fun
def step_best(L,R,w):
    # concave in (v,w): grid, then grids three times finer about the best
    e=np.unique(np.r_[L[np.isfinite(L)],R[np.isfinite(R)]]);top=-np.inf
    for s in e:
        cv=cw=.5;h=.5
        for it in range(16):
            g=np.linspace(-h,h,21);V,W=np.meshgrid(np.clip(cv+g,0,1),np.clip(cw+g,0,1));k=V<=W
            V,W=V[k],W[k]
            G=lambda x:0*V if x<s else (V if x==s else W)
            with np.errstate(all='ignore'):
                t=sum(n*np.log((G(b) if np.isfinite(b) else 1.)-(G(a) if np.isfinite(a) else 0.)) for a,b,n in zip(L,R,w))
            t=np.where(np.isnan(t),-np.inf,t);j=int(np.argmax(t));top=max(top,t[j]);cv,cw=V[j],W[j]
            if it>1:h/=3
    return top
C=collections.Counter();t0=time.time();shown=0;i=0
while time.time()-t0<50:
    i+=1
    d=['Weibull','Normal','Logistic','GumbelLEV'][i%4]
    x=[];c=[];n=[]
    for _ in range(rng.integers(2,6)):
        k=rng.integers(0,3);a=int(rng.integers(1,5));m=int(rng.integers(1,6))
        if k==0:x.append([a,a]);c.append(1)
        elif k==1:x.append([a,a]);c.append(-1)
        else:x.append([a,a+int(rng.integers(1,3))]);c.append(2)
        n.append(m)
    x=np.array(x,float);c=np.array(c);w=np.array(n,float)
    L=np.where(c==-1,-np.inf,x[:,0]);R=np.where(c==1,np.inf,x[:,1])
    if not np.any(c!=1):continue
    from collections import namedtuple
    sb=step_best(L,R,w)
    try:
        m=getattr(sp,d).fit(x,c=c,n=n,lfp=True);st=('fit',m.maximum,m.maximum_exists);ll=-float(m.neg_ll())
    except Exception as e: st=('refused',type(e).__name__);ll=None
    mb=member_best(d,L,R,w)
    if st[0]=='refused': bad=mb>sb+1e-7
    else: bad=(st[2] is True and max(ll,mb)<sb-1e-6) or mb>ll+1e-5
    C[(st,)+(('BAD',) if bad else ())]+=1
    if bad or (st[0]=='fit' and st[2] is not True and shown<4):
        shown+=1;print('BAD' if bad else 'note',d,x.tolist(),c.tolist(),n,st,'fit',ll,'member',mb,'step',sb)
for k,v in C.items():print(k,v)
