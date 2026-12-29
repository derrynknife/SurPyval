# the definitions of TruncatedDefinitions/TruncatedPackage beside SurPyval, random rows of every kind and window
import warnings,numpy as np,surpyval as sp
from scipy.stats import norm
warnings.simplefilter("ignore"); inf=np.inf
F={"normal":(norm.cdf,norm.pdf),"logistic":(lambda z:1/(1+np.exp(-z)),lambda z:np.exp(-z)/(1+np.exp(-z))**2),"smallest":(lambda z:-np.expm1(-np.exp(z)),lambda z:np.exp(z-np.exp(z))),"largest":(lambda z:np.exp(-np.exp(-z)),lambda z:np.exp(-z-np.exp(-z)))}
SF={"normal":norm.sf,"logistic":lambda z:1/(1+np.exp(z)),"smallest":lambda z:np.exp(-np.exp(z)),"largest":lambda z:-np.expm1(-np.exp(-z))}
fam={"Normal":("normal",0),"Logistic":("logistic",0),"Gumbel":("smallest",0),"GumbelLEV":("largest",0),"Weibull":("smallest",1),"LogNormal":("normal",1),"LogLogistic":("logistic",1)}
r=np.random.default_rng(20261229); worst=0; k=0
for name,(law,age) in fam.items():
    for t in range(40):
        n=int(r.integers(3,8)); rows=[]
        for i in range(n):
            e=np.sort(r.uniform(.5,9.5,4)); kind=int(r.integers(0,4)); lo=e[0] if r.random()<.5 else (0. if age else -inf); hi=e[3] if r.random()<.5 else inf
            rows.append((kind,e[1],e[2],lo,hi,int(r.integers(1,4))))
        x=[];c=[];
        for kind,p,q,lo,hi,w in rows: x.append([p,q] if kind==3 else p); c.append([0,1,-1,2][kind])
        kw=dict(x=np.array([v if isinstance(v,list) else [v,v] for v in x]) if any(isinstance(v,list) for v in x) else np.array(x),c=np.array(c),n=np.array([q[5] for q in rows]),tl=np.array([q[3] for q in rows]),tr=np.array([q[4] for q in rows]))
        hr=float(r.choice([1.,.4,2.5]))
        try: m=getattr(sp,name).fit(**kw,hr=hr) if hr!=1 else getattr(sp,name).fit(**kw)
        except Exception as ex: continue
        th=np.array([r.uniform(2,8),r.uniform(.6,3)])
        if name in("LogNormal",): th[0]=np.log(th[0])
        try: got=float(m.log_likelihood_at(list(th)))
        except Exception as ex: continue
        a,b=(th[1],-th[1]*np.log(th[0])) if name in("Weibull","LogLogistic") else (1/th[1],-th[0]/th[1])
        cdf,pdf=F[law]; sf=SF[law]; Sv=lambda y:1. if y==-inf else 0. if y==inf else sf(a*y+b)**hr; Fv=lambda y:0. if y==-inf else 1. if y==inf else (cdf(a*y+b) if hr==1 else -np.expm1(hr*np.log(sf(a*y+b)))); ch=lambda p,q: Sv(p)-Sv(q) if Sv(p)<.5 else Fv(q)-Fv(p)
        dens=lambda y:a*hr*pdf(a*y+b)*sf(a*y+b)**(hr-1)
        L=(lambda v:(-inf if v<=0 else np.log(v))) if age else (lambda v:v); ll=0
        for kind,p,q,lo,hi,w in rows:
            l,h=L(lo),L(hi) if hi<inf else inf
            s=dens(L(p)) if kind==0 else ch(L(p),h) if kind==1 else ch(l,L(p)) if kind==2 else ch(L(p),L(q))
            ll+=w*(np.log(s)-np.log(ch(l,h)))-(w*np.log(p) if kind==0 and age else 0)
        k+=1; worst=max(worst,abs(got-ll)/max(1,abs(ll)))
        if abs(got-ll)>1e-7*max(1,abs(ll)): print(name,t,"hr",hr,got,ll)
    print(name,k,"worst %.1e"%worst,flush=True)
