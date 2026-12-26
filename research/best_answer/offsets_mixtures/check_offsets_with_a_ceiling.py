# independent check: grid+NM search with own likelihood vs package fits, many small samples
import sys, numpy as np, warnings, surpyval as s, time
from scipy.optimize import minimize
from scipy import stats
seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
def gen(kind):
    n=rng.integers(3,14); x=rng.weibull(rng.choice([.8,1.5,3]),n)*10+rng.choice([0,4,-7]); 
    if rng.random()<.4: x=np.round(x)
    rows=[];tl=[]
    for v in x:
        r=rng.random(); l=-np.inf
        if kind=='er' : rows.append((v,v) if r<.7 else (v,np.inf))
        elif kind=='any': rows.append((v,v) if r<.5 else (v,np.inf) if r<.65 else (-np.inf,v) if r<.8 else (v,v+rng.integers(1,5)))
        elif kind=='late':
            rows.append((v,v) if r<.7 else (v,np.inf)); l=v-rng.exponential(5)-.1 if rng.random()<.5 else -np.inf
        tl.append(l)
    return np.array(rows),np.array(tl)
def H(fam,z,p):  # cumulative hazard, log hazard
    z=np.maximum(z,0)
    if fam=='Exponential': return p[0]*z, np.log(p[0])+0*z
    if fam=='Rayleigh': return .5*(z/p[0])**2, np.log(z)-2*np.log(p[0])
    if fam=='Gompertz': return p[1]*np.expm1(p[0]*z)/p[0] if p[0]!=0 else p[1]*z, np.log(p[1])+p[0]*z
def ll(fam,rows,tl,g,p):
    a,b=rows.T; ex=a==b
    if np.any(ex&(a<g)): return -np.inf
    with np.errstate(all='ignore'):
        Ha,_=H(fam,np.where(np.isfinite(a),a-g,0),p); out=np.zeros(len(a))
        Hb,h=H(fam,np.where(np.isfinite(b),b-g,0),p)
        inter=~ex&np.isfinite(b)
        out=np.where(ex,h-Hb,np.where(inter,np.log(np.maximum(np.exp(-Ha)-np.exp(-Hb),0)),-Ha))
        Ht,_=H(fam,np.where(np.isfinite(tl),tl-g,0),p)
        v=np.sum(out+Ht)
    return v if np.isfinite(v) else -np.inf
stat={}
t0=time.time(); bad=0
while time.time()-t0<30:
    fam=rng.choice(['Exponential','Rayleigh','Gompertz']); kind=rng.choice(['er','any','late'])
    rows,tl=gen(kind)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m=getattr(s,fam).fit(xl=rows[:,0],xr=rows[:,1],tl=tl if kind=='late' else None,offset=True)
    except Exception as e:
        stat[(fam,kind,type(e).__name__)]=stat.get((fam,kind,type(e).__name__),0)+1; continue
    stat[(fam,kind,m.maximum)]=stat.get((fam,kind,m.maximum),0)+1
    if m.maximum!='verified': continue
    L0=ll(fam,rows,tl,m.gamma,m.params)
    if abs(L0+m.neg_ll())>1e-6: print('ll differs',fam,kind,L0,-m.neg_ll(),rows.tolist()); bad+=1
    ex=rows[:,0]==rows[:,1]; top=min(np.r_[rows[ex,0],rows[np.isfinite(rows[:,1]),1]]); 
    best=-np.inf
    for k in range(4):
        if fam=='Gompertz': th=np.array([rng.normal(0,.3),np.log(m.params[1])+rng.normal()])
        else: th=np.array([np.log(m.params[0])+rng.normal()])
        st=np.r_[rng.normal(0,2),th]
        def f(u):
            g=top-np.exp(-u[0]*3) if fam!='x' else 0
            p=[u[1],np.exp(u[2])] if fam=='Gompertz' else [np.exp(u[1])]
            return -ll(fam,rows,tl,g,p)
        with np.errstate(all='ignore'):
            r=minimize(f,st,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-10,maxiter=1500))
        best=max(best,-r.fun)
    if best>L0+m.maximum_gap+1e-9: bad+=1; print('BEATEN',fam,kind,best-L0,m.maximum_gap,m.gamma,m.params,rows.tolist(),tl.tolist())
for k in sorted(stat): print(k,stat[k])
print('bad',bad)
