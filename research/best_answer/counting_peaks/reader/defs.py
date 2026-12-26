"""Definitions.lean written out in Python, beside the package. Seeds fixed: 71000 + s."""
import numpy as np, surpyval as sp, warnings; warnings.simplefilter("ignore")
surv=lambda a,b,x: np.exp(-(x/a)**b); dens=lambda a,b,x: b/a*(x/a)**(b-1)*np.exp(-(x/a)**b)
between=lambda a,b,p,q: surv(a,b,p) if q==np.inf else surv(a,b,p)-surv(a,b,q)
def seen(a,b,w):
    k,u,v,l,r,n=w
    return dens(a,b,u) if k==0 else between(a,b,u,r) if k==1 else between(a,b,l,u) if k==-1 else between(a,b,u,v)
def legal(w):
    k,u,v,l,r,n=w
    return n>0 and l>=0 and {0:l<u<=r,1:l<=u<r,-1:l<u<=r,2:l<=u<v<=r}[k]
ll=lambda R,a,b: sum(w[5]*(np.log(seen(a,b,w))-np.log(between(a,b,w[3],w[4]))) for w in R)
print("log_likelihood_at:",hasattr(sp.Weibull.fit([1,2,3]),"log_likelihood_at"))
worst=0;m_=0;cnt=0
def pack(R): return dict(x=[[w[1],w[2]] if w[0]==2 else [w[1],w[1]] for w in R],c=[w[0] for w in R],n=[w[5] for w in R],tl=[w[3] for w in R],tr=[w[4] for w in R])
for s in range(300):
    r=np.random.default_rng(71000+s); R=[]
    while len(R)<8:
        k=int(r.choice([0,1,-1,2])); l=float(r.choice([0,0,1,2])); q=float(r.choice([np.inf,np.inf,8,9])); u=float(r.integers(0,10)); v=u+float(r.integers(1,4)); w=(k,u,v,l,q,int(r.integers(1,4)))
        if legal(w): R.append(w)
    try: M=sp.Weibull.fit(**pack(R))
    except Exception as e: m_+=1; continue
    for a,b in ((5,1.3),(3,.6),(9,3.)):
        d=float(M.log_likelihood_at([a,b]))-ll(R,a,b); worst=max(worst,abs(d)/(1+abs(ll(R,a,b)))); cnt+=1
print("compared",cnt,"not fitted",m_,"worst",worst)
base=[(0,4.,0,0.,np.inf,1),(0,6.,0,0.,np.inf,1),(0,3.,0,0.,np.inf,1)]
for name,w in {"running at its window's end":(1,8.,0,0.,8.,1),"failed at the start of its window":(0,2.,0,2.,np.inf,1),"found failed at the start":(-1,2.,0,2.,np.inf,1),"exact at 0":(0,0.,0,0.,np.inf,1),"interval beyond window":(2,1.,5.,2.,np.inf,1),"interval ends after window":(2,3.,9.,0.,8.,1),"empty interval":(2,3.,3.,0.,np.inf,1),"running before entry":(1,1.,0,2.,np.inf,1),"failed at the window's end":(0,8.,0,0.,8.,1),"weight 0":(0,8.,0,0.,np.inf,0),"running at entry":(1,2.,0,2.,np.inf,1),"negative tl":(0,5.,0,-1.,np.inf,1),"weight 0.5":(0,8.,0,0.,np.inf,.5),"running at 0":(1,0.,0,0.,np.inf,1),"interval to infinity":(2,3.,np.inf,0.,np.inf,1)}.items():
    try: M=sp.Weibull.fit(**pack(base+[w])); o=("fitted, ll",float(M.log_likelihood_at([5,1.3])),"definition",float(ll(base+[w],5,1.3)))
    except Exception as e: o=(type(e).__name__,str(e)[:90])
    print(f"{name:36s}legal {legal(w)}",o)
