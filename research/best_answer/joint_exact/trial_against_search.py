"""Random samples: each bound by Newton and by today's search. Seeds fixed first."""
import signal,sys,time,json,warnings,numpy as np,surpyval as sp
from surpyval.univariate.joint import _bounds as B,_newton as N
from surpyval._likelihood_ratio.search import critical_value,signed_side
part,parts,count=map(int,sys.argv[1:4]); out=open(sys.argv[4],"a")
class Got(Exception): pass
def psi_of(m,t0,data):
    keep=B._by_newton; got=[]
    def grab(model,of,al,side): got.append(of); raise Got
    B._by_newton=grab
    try: m.cb([t0],**({} if "Z" not in data else {"Z":[1.]}),method="lr")
    except Got: pass
    B._by_newton=keep
    return got[0]
def sample(seed):
    r=np.random.default_rng([20261228,55,seed]); n=int(r.choice([15,25,40,60])); zeta=float(r.choice([0,.4,1.,1.6,-.6])); unit=float(r.choice([1e-3,1.,365.])); my=float(r.choice([1e-2,1.,100.])); noise=float(r.choice([.2,.5,1.]))
    sd=float(r.choice([.02,.1,.2])); rho=float(r.choice([-.6,0,.6])); b=r.multivariate_normal([1,.3],[[.25,rho*.5*sd],[rho*.5*sd,sd*sd]],n); z=r.integers(0,2,n).astype(float) if r.random()<.5 else None
    g=np.linspace(0,10,2001)[1:]; lin=0 if z is None else .5*z[:,None]
    H=np.cumsum(.03*g**.8*np.exp(zeta*(b[:,:1]+b[:,1:]*g-2)+lin),1)*g[0]; k=np.array([np.searchsorted(h,e) for h,e in zip(H,r.exponential(size=n))]); d=k<g.size; T=np.where(d,g[np.minimum(k,g.size-1)],10.)
    every=float(r.choice([1.,2.])); mk=[]
    for bi,x in zip(b,T):
        t=np.arange(0,x+1e-9,every); mk.append(dict(zip((t*unit).tolist(),((bi[0]+bi[1]*t+noise*r.normal(size=t.size))*my).tolist())))
    kind=r.choice(["value","slope","cumulative","AFT","diagonal","value","value"]); f={"value":sp.WeibullJointPH,"AFT":sp.WeibullJointAFT,"diagonal":sp.JointPH(sp.Weibull,random_effects="diagonal")}.get(kind) or sp.JointPH(sp.Weibull,link=str(kind))
    kw={} if z is None else {"Z":z[:,None]}
    return f"{seed} {kind} n{n} zeta{zeta} unit{unit} my{my}",f,dict(x=T*unit,c=(~d).astype(int),markers=mk,**kw),r,unit
OLD={}
for seed in range(part,count,parts):
    name,f,data,r,unit=sample(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: m=f.fit(**data)
        except Exception as e: print(json.dumps(dict(name=name,fit=str(e)[:80])),file=out,flush=True); continue
    names=m.parameter_names; eff=[p for p in names if p.endswith("effect")][0]; ask=[eff,str(r.choice([p for p in names if p!=eff])),"cb"]; a=float(r.choice([.05,.05,.2,.01])); side=str(r.choice(["two-sided","two-sided","lower","upper"]))
    t0=float(np.median(data["x"])); best=float(m.neg_ll()); edge=[str(p) for p in B.held_on_edge(m)]
    for what in ask:
        if what=="cb": of=psi_of(m,t0,data)
        else: of=what
        al,sd_=signed_side(a,side); crit=critical_value(al,sd_); ways={"two-sided":(-1.,1.),"lower":(-1.,),"upper":(1.,)}[sd_]
        rec=dict(name=name,what=what,alpha=a,side=side,edge=edge,maximum=m.maximum); t=time.time()
        try: rec["new"]=N.bounds(m,of,crit,ways,best)
        except N.NotFound as e: rec["new"]=None; rec["why"]=str(e)
        rec["tn"]=time.time()-t; t=time.time()
        k=(name,what,a,side)
        if k in OLD: rec.update({z:OLD[k][z] for z in ('old','to','warn')}); print(json.dumps(rec),file=out,flush=True); continue
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            def late(*a): raise TimeoutError('cap')
            signal.signal(signal.SIGALRM,late); signal.alarm(200)
            try: rec["old"]=[float(v) for v in B.profile_bounds(B.region(m),of,a,side)]
            except Exception as e: rec["old"]=str(e)[:80]
        signal.alarm(0)
        rec["to"]=time.time()-t; rec["warn"]=[str(w.message)[:100] for w in W]; print(json.dumps(rec),file=out,flush=True)
