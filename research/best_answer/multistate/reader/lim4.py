"""The limits of lim.py at this head: what is said, and the likelihood on the way out."""
import sys; sys.argv=["x","0","0"]; exec(open("lim.py").read())
from scipy.optimize import minimize
from scipy.integrate import quad
def nll(p,W,E,N):
    (a,ka),(b,kb)=p; tot=0
    y=np.linspace(0,1,200001)
    for (lo,hi),e,n in zip(W,E,N):
        t=lo+(hi-lo)*y; Ha=(t/a)**ka; Hb=(t/b)**kb; S=np.exp(-Ha-Hb)
        # P(cause a)= int S_b dF_a : sums of differences of the exact other law at mid
        Fa=-np.diff(np.exp(-Ha)); Fb=-np.diff(np.exp(-Hb)); m=(t[1:]+t[:-1])/2
        pa=np.sum(Fa*np.exp(-(m/b)**kb)); pb=np.sum(Fb*np.exp(-(m/a)**ka))
        tot-=n*np.log({"a":pa,"b":pb,None:pa+pb}[e])
    return tot
for s in (119,137,161,226,291,320):
    r=np.random.default_rng(31000+s); k=int(r.integers(2,5)); W=[]; E=[]; N=[]
    for w in range(k):
        for q in ("a","b",None):
            if q=="b" and w>0 and r.random()<.7: continue
            m=int(r.integers(0,8))
            if m: W.append([w,w+1.]);E.append(q);N.append(m)
    with warnings.catch_warnings(record=True) as w_:
        warnings.simplefilter("always")
        try: m=sp.ParametricCompetingRisks.fit(np.array(W),np.array(E,object),c=np.full(len(E),2),n=np.array(N),dist=sp.Weibull)
        except Exception as x: print(s,repr(x)[:100]); continue
    p=[v.params for v in m.models.values()]; print(s,m.maximum,m.neg_ll(),np.round(p,3).tolist(),[str(u.message)[:60] for u in w_],m.maximum_exists().exists if hasattr(m,"maximum_exists") and callable(m.maximum_exists) else None)
    j=int(np.argmax([q[1] for q in p])); 
    for kk in (5,10,20,40,80,300,2000):
        def f(v):
            q=[list(u) for u in p]; q[j]=[np.exp(v[0]),kk]; q[1-j]=[np.exp(v[1]),np.exp(v[2])]
            with np.errstate(all="ignore"):
                z=nll(q,W,E,N); return z if np.isfinite(z) else 1e9
        o=min((minimize(f,[np.log(g),np.log(p[1-j][0]),np.log(p[1-j][1])],method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=1500)) for g in (p[j][0],)),key=lambda u:u.fun); print("   shape",kk,round(o.fun,7),np.exp(o.x).round(3),flush=True)
