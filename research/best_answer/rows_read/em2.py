src=open("em.py").read(); exec(src[:src.index("n=40; life=")].replace("g=np.random.default_rng(11); ","g=np.random.default_rng(11)\n")); exec(src[src.index("def W("):src.index("T=[5.,8.]")]); T=[5.,8.]
# items: events at ages, each item watched to its end; silent ones watched to 1.0, before any event
def ev(k,panel):
    g=np.random.default_rng(5); x=[];i=[];c=[];n=[]
    for u in range(20):
        t=np.sort(1.2+g.uniform(0,9,g.poisson(4))); end=10.5
        if panel:
            edges=[0.,3.,6.,10.5]; cnt=np.histogram(t,edges)[0]
            for a,b,m in zip(edges[:-1],edges[1:],cnt): x.append([a,b]);i.append(u);c.append(2);n.append(int(m))
        else:
            for v in t: x.append([v,v]);i.append(u);c.append(0);n.append(1)
            x.append([end,end]);i.append(u);c.append(1);n.append(1)
    for u in range(k):
        if panel: x.append([0.,1.]);i.append(100+u);c.append(2);n.append(0)
        else: x.append([1.,1.]);i.append(100+u);c.append(1);n.append(1)
    x=np.array(x); return dict(x=x if panel else x[:,0],i=np.array(i),c=np.array(c),n=np.array(n))
go("NonParametricCounting mcf_cb, ages",lambda k:W(rc.NonParametricCounting.fit(**ev(k,0)).mcf_cb(T)))
go("NonParametricCounting mcf_cb, counts in windows",lambda k:W(rc.NonParametricCounting.fit(**ev(k,1)).mcf_cb(T)))
import inspect; print(list(inspect.signature(rc.PanelCountMCF.fit).parameters))
def pan(k): d=ev(k,1); return dict(x=d["x"][:,1],i=d["i"],n=d["n"])
go("PanelCountMCF mcf_cb",lambda k:W(rc.PanelCountMCF.fit(**pan(k)).mcf_cb(T)))
go("PanelCountMCF mcf_cb, bootstrap",lambda k:W(rc.PanelCountMCF.fit(**pan(k)).mcf_cb(T,method="bootstrap",n_boot=60,random_state=1)))
# two series
def bi(k):
    g=np.random.default_rng(3); L=g.weibull(2.,(30,2))*8+1.2; lo=np.floor(L); xl=np.where(lo<1,1.01,lo); xr=lo+1
    if k: xl=np.vstack([xl,np.ones((k,2))]); xr=np.vstack([xr,np.full((k,2),inf)])
    return dict(xl=xl,xr=xr)
go("BivariateTurnbull cb",lambda k:W(mv.BivariateTurnbull.fit(**bi(min(k,60))).cb([[5.,5.]])))
go("BivariateTurnbull cb bootstrap",lambda k:W(mv.BivariateTurnbull.fit(**bi(min(k,60))).cb([[5.,5.]],method="bootstrap",n_boot=20,random_state=1)))
# frailty by EM; masked causes
g=np.random.default_rng(2); m=60; z=g.integers(0,2,m).astype(float); grp=np.arange(m)//4; u=g.gamma(2,.5,15)[grp]; y=np.round((g.exponential(1,m)/u/np.exp(.6*z))**.5*6+1.2,2); cc=(g.random(m)<.2).astype(int)
def fr(k): return dict(x=np.r_[y,np.ones(k)],Z=np.r_[z,np.arange(k)%2][:,None],c=np.r_[cc,np.ones(k,int)]),np.r_[grp,100+np.arange(k)//4]
for nm in("CoxFrailty","WeibullFrailty","CoxMixedEffects"):
    f=getattr(sp,nm); 
    go(nm+" standard errors, silent groups",lambda k:np.round(np.ravel(f.fit(**fr(k)[0],groups=fr(k)[1]).standard_errors())[:3],4).tolist())
import re,subprocess
