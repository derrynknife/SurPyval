from sweep import *
from s5h import *
P=sys.argv[1]
if P=="multi":
    from surpyval.multistate import ParametricMultiState as M,ParametricMultiStateRegression as MR,TransitionMatrix
    n=40
    for dn in("Weibull","LogNormal","Exponential"):
        dist=getattr(sp,dn)
        for kind in("L","R"):
            A,B,Z=rows(kind,n=n)
            def ms(d,lay,reg=False,clock="forward"):
                x,c=d["x"],d["c"]; X=x if x.ndim==2 else np.column_stack([x,x]); X=X.astype(float).copy(); X[c==-1,0]=-inf; e=np.array([None if q==1 else "dead" for q in c],object); tl=np.where(np.isfinite(d.get("tl",np.full(n,-inf))),d.get("tl",0),0.)
                k=dict(tl=tl,i=np.arange(n)); 
                if "tr" in d: k["tr"]=d["tr"]
                v=X if (X[:,0]!=X[:,1]).any() else X[:,0]
                m=MR.fit(v,Z[:,:1],e,np.array(["up"]*n,object),model=sp.PH(dist),**k) if reg else M.fit(v,e,np.array(["up"]*n,object),dist=dist,clock=clock,**k)
                return m,np.r_[[float(m.neg_ll()) if callable(m.neg_ll) else m.neg_ll],np.ravel(m.occupancy([4,8,12],[1.],"dead") if reg else m.occupancy([4,8,12],"dead"))],None,None
            both(f"ParametricMultiState({dn})",kind,lambda d:ms(d,0),A,B)
            for d,t in((A,"coded"),(B,"intervals")):
                try: m=ms(d,0)[1]; w=dist.fit(**A); print(f"   {t}: neg_ll {m[0]:.6f}  one-life fit {w.neg_ll():.6f}")
                except Exception as e_: print("   ",t,repr(e_)[:250])
            if dn=="Weibull":
                both("ParametricMultiStateRegression",kind,lambda d:ms(d,0,True),A,B); both("ParametricMultiState reset clock",kind,lambda d:ms(d,0,clock="reset"),A,B)
if P=="tvc":
    n=40
    for nm in("WeibullPH","WeibullAFT","WeibullPO","WeibullAH","CoxPH"):
        f=getattr(sp,nm); g=np.random.default_rng(2); L=np.round(8*g.weibull(1.8,n)+3,1); i=np.repeat(np.arange(n),2); xl=np.ravel(np.column_stack([np.zeros(n),L*.5])); xr=np.ravel(np.column_stack([L*.5,L])); Z=g.normal(size=2*n).round(1)
        for cc in(-1,2):
            c=np.ravel(np.column_stack([np.ones(n),np.where(np.arange(n)%4==0,cc,0)])).astype(int)
            try: m=f.fit_tvc(i,xl,xr,c,Z); print(nm,"fit_tvc c =",cc,"fits",np.round(m.params,4))
            except Exception as e: print(nm,"fit_tvc c =",cc,"refuses:",str(e)[:220])
        try: m=f.fit_tvc(i,xl,xr,np.tile([1,0],n),Z,tr=np.repeat(L+3,2)); print(nm,"tr fits")
        except Exception as e: print(nm,"fit_tvc tr refuses:",str(e)[:200])
if P=="joint":
    g=np.random.default_rng(3); n=30
    for kind in("L","R"):
        A,B,Z=rows(kind,n=n,seed=11); mk=[{0.:2.+.3*g.normal(),1.:2.2+.3*g.normal()} for _ in range(n)]
        for nm in("WeibullJointPH","WeibullJointAFT"):
            for how in("joint","two-stage"):
                kw={} if how=="joint" else dict(how=how)
                both(f"{nm} {how}",kind,lambda d:(lambda m:(m,np.r_[np.ravel(m.params),flat(m.neg_ll() if callable(m.neg_ll) else m.neg_ll)],None,None))(getattr(sp,nm).fit(**d,markers=mk,**kw)),A,B,tol=5e-3)
if P=="torch":
    import torch
    from surpyval.torch import nll,targets
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40)
        for dn,p in(("Weibull",(8.,1.7)),("LogNormal",(2.,.6)),("Exponential",(.1,)),("Gumbel",(9.,3.)),("LogLogistic",(8.,2.5)),("Normal",(8.,3.)),("Gamma",(3.,.4)),("Logistic",(8.,2.)),("GumbelLEV",(7.,3.)),("Gompertz",(.1,.1)),("Rayleigh",(7.,))):
            f=getattr(sp,dn); q=dict(zip(f.parameter_names,p))
            both(f"torch nll({dn})",kind,lambda d:(None,[float(nll(f,targets(**d,dtype=torch.float64),{a:torch.tensor(b,dtype=torch.float64) for a,b in q.items()},reduction="sum"))],None,None),A,B,tol=1e-9)
            both(f"   torch beside fit's own likelihood ({dn})",kind,lambda d:(None,[float(nll(f,targets(**d,dtype=torch.float64),{a:torch.tensor(b,dtype=torch.float64) for a,b in q.items()},reduction="sum")) if d is A else float(f._neg_ll_func(sp.SurpyvalData(**A),*p,0.,0.,1.))],None,None),A,B,tol=1e-9)
        f=sp.Weibull; mx=torch.tensor([.3,-.2],dtype=torch.float64); both("torch nll(Weibull) mixture",kind,lambda d:(None,[float(nll(f,targets(**d,dtype=torch.float64),{"alpha":torch.tensor([5.,11.],dtype=torch.float64),"beta":torch.tensor([1.5,3.],dtype=torch.float64)},mixture=mx,reduction="sum"))],None,None),A,B,tol=1e-9)
if P=="pymc":
    import pytensor,pytensor.tensor as pt
    from surpyval.pymc import log_likelihood,mixture_log_likelihood
    ev=lambda t:float(pytensor.function([],t)())
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40)
        for dn,p in(("Weibull",(8.,1.7)),("LogNormal",(2.,.6)),("Exponential",(.1,)),("Gumbel",(9.,3.)),("LogLogistic",(8.,2.5)),("Normal",(8.,3.)),("Gamma",(3.,.4))):
            f=getattr(sp,dn); q=dict(zip(f.parameter_names,map(pt.constant,p)))
            both(f"pymc log_likelihood({dn})",kind,lambda d:(None,[ev(log_likelihood(f,**d,**q)) if d is A else -float(f._neg_ll_func(sp.SurpyvalData(**B),*p,0.,0.,1.))],None,None),A,B,tol=1e-9)
        both("pymc mixture(Weibull)",kind,lambda d:(None,[ev(mixture_log_likelihood(sp.Weibull,**d,weights=np.array([.4,.6]),alpha=pt.constant(np.array([5.,11.])),beta=pt.constant(np.array([1.5,3.]))))],None,None),A,B,tol=1e-9)
        both("pymc log_likelihood(WeibullPH)",kind,lambda d:(None,[ev(log_likelihood(sp.WeibullPH,**d,Z=Z[:,:1],alpha=pt.constant(8.),beta=pt.constant(1.7),coef_0=pt.constant(.4)))],None,None),A,B,tol=1e-9)
