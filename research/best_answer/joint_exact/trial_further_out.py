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
    r=np.random.default_rng([20261228,55,seed]); n=int(r.choice([15,20,25])); zeta=float(r.choice([0,.4,1.,1.6,-.6])); unit=float(r.choice([1e-3,1.,365.])); my=float(r.choice([1e-2,1.,100.])); noise=float(r.choice([.2,.5,1.]))
    sd=float(r.choice([.02,.1,.2])); rho=float(r.choice([-.6,0,.6])); b=r.multivariate_normal([1,.3],[[.25,rho*.5*sd],[rho*.5*sd,sd*sd]],n); z=r.integers(0,2,n).astype(float) if r.random()<.5 else None
    g=np.linspace(0,10,2001)[1:]; lin=0 if z is None else .5*z[:,None]
    H=np.cumsum(.03*g**.8*np.exp(zeta*(b[:,:1]+b[:,1:]*g-2)+lin),1)*g[0]; k=np.array([np.searchsorted(h,e) for h,e in zip(H,r.exponential(size=n))]); d=k<g.size; T=np.where(d,g[np.minimum(k,g.size-1)],10.)
    every=float(r.choice([1.,2.])); mk=[]
    for bi,x in zip(b,T):
        t=np.arange(0,x+1e-9,every); mk.append(dict(zip((t*unit).tolist(),((bi[0]+bi[1]*t+noise*r.normal(size=t.size))*my).tolist())))
    kind=r.choice(["value","slope","AFT","diagonal","value"]); f={"value":sp.WeibullJointPH,"AFT":sp.WeibullJointAFT,"diagonal":sp.JointPH(sp.Weibull,random_effects="diagonal")}.get(kind) or sp.JointPH(sp.Weibull,link=str(kind))
    kw={} if z is None else {"Z":z[:,None]}
    return f"{seed} {kind} n{n} zeta{zeta} unit{unit} my{my}",f,dict(x=T*unit,c=(~d).astype(int),markers=mk,**kw),r,unit
from scipy.optimize import minimize
for seed in range(part,count,parts):
    name,f,data,r,unit=sample(seed+3000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t=time.time()
        try: m=f.fit(**data)
        except Exception as e: print(json.dumps(dict(name=name,fit=str(e)[:80])),file=out,flush=True); continue
        tf=time.time()-t
        names=m.parameter_names; best=float(m.neg_ll()); edge=[str(p) for p in B.held_on_edge(m)]; t0=float(np.median(data["x"]))
        eff=[p for p in names if p.endswith("effect")][0]; ask=[eff,"cb"]+[str(q) for q in r.choice([p for p in names if p!=eff],3,replace=False)]
        a=float(r.choice([.05,.01])); crit=critical_value(a,"two-sided")
        for what in ask:
            of=psi_of(m,t0,data) if what=="cb" else what
            for w in (-1.,1.):
                rec=dict(name=name,what=what,alpha=a,way=w,edge=edge,maximum=m.maximum,fit=None,tf=tf); rec.pop("fit"); t=time.time()
                try:
                    with np.errstate(all="ignore"):
                        sp_=N._space(m,best)
                        if m.maximum not in ('verified','not proven'): raise N.NotFound('no peak')
                        lim=None if callable(of) else N.at_an_end(sp_,of,w,crit/2)
                        if lim is not None: rec['limit']=lim; rec['tn']=time.time()-t; print(json.dumps(rec),file=out,flush=True); continue
                        aim=N.Aim(sp_,of if callable(of) else int(np.sum(sp_.mask[:names.index(of)])),w); v,z=N.end(sp_,aim,crit); rec["new"]=aim.told(v)
                except (N.NotFound,ValueError,ArithmeticError,np.linalg.LinAlgError) as e: rec["why"]=str(e)[:90]
                rec["tn"]=time.time()-t
                if "new" in rec:
                    far=[]; c=crit/2; k=z.size
                    for q in range(6):
                        s0=r.normal(size=k); s0*=.9*np.sqrt(2*c)/np.linalg.norm(s0)
                        def con(x):
                            v_=sp_.F(x); return c-(v_ if np.isfinite(v_) else 1e3)
                        def dcon(x):
                            v_=sp_.F(x); return -sp_.slope(x) if np.isfinite(v_) else np.zeros(k)
                        try:
                            with np.errstate(all="ignore"):
                                g=minimize(lambda x:-aim(x),s0,jac=lambda x:-aim.slope(x),constraints=[dict(type="ineq",fun=con,jac=dcon)],method="SLSQP",options=dict(maxiter=60,ftol=1e-10))
                                if con(g.x)>-1e-6: far.append(float(aim(g.x)-v))
                        except (N.NotFound,ValueError,ArithmeticError,np.linalg.LinAlgError): pass
                    rec["far"]=far; rec["scale"]=float(np.linalg.norm(aim.slope(np.zeros(k)))*np.sqrt(2*c))
                print(json.dumps(rec),file=out,flush=True)
