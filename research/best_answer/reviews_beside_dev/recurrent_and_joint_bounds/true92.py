"""Each end of induced_cb beside my own climbs (whitened, 12 starts, SLSQP again and again, kept in the region): true92.py P Q OUT SEEDS"""
import json,sys,warnings,time,textwrap,numpy as np; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from scipy.optimize import minimize; from scipy.stats import chi2,norm; from surpyval.degradation import DegradationAnalysis as D; from surpyval.degradation._induced_lr import InducedFit
P,Q=int(sys.argv[1]),int(sys.argv[2]); out=open(sys.argv[3],"w"); f_=sys.argv[4]
src=open(f_).read().split('if WHAT=="deg":')[1].split("        for age in")[0].split("for j in range(P,80,Q):\n")[1]; src=textwrap.dedent(src.split("        try: m=")[0])
for j in range(P,80,Q):
    ns=dict(np=np,j=j); exec(src,ns)
    try: m=D.fit(ns["t"],ns["y"],ns["i"],threshold=ns["th"],path=ns["path"])
    except Exception as e: continue
    al=(.05,.2,.01)[j%3]; bd=("two-sided","two-sided","lower","upper")[(j//4)%4]; on=("ff","sf")[j%2]
    for age in (900.,1500.,2500.):
        kept=[]; reg=InducedFit.region
        def keep(self): kept.append(self); return reg(self)
        InducedFit.region=keep; t=time.process_time()
        try: v=np.atleast_1d(np.ravel(m.induced_cb(age,on=on,alpha_ci=al,bound=bd))); err=None
        except Exception as e: err=repr(e)[:100]
        t=time.process_time()-t; InducedFit.region=reg
        if err or not kept: print(json.dumps(dict(k=[j,age],err=err)),file=out,flush=True); continue
        f=kept[-1]; xt=np.array([age]); row=f.design_at(xt)[0]
        # (the design in the path's own time, where it has one)
        best=f.neg_ll(f.theta); H=f._hessian(f.theta); d=np.sqrt(np.maximum(np.abs(np.diag(H)),1e-12*np.abs(np.diag(H)).max())); e,V=np.linalg.eigh(H/np.outer(d,d)); S=(V/np.sqrt(np.maximum(np.abs(e),1e-3*e.max())))/d[:,None]; half=chi2.ppf(1-al if bd=="two-sided" else 1-2*al,1)/2; p=f.theta.size
        z=lambda w:float(f.z(f.theta+S@w,row[None,:])[0]); g=lambda w:f.neg_ll(f.theta+S@w)-best-half; dg=lambda w:S.T@f.neg_ll_grad(f.theta+S@w)
        ends=[]
        for way in (-1,1):
            r=np.random.default_rng(3); top=way*z(np.zeros(p))
            for q in range(12):
                w=r.normal(size=p)*(q>0); w*=.7*np.sqrt(2*half)/max(np.linalg.norm(w),1e-9)
                for _ in range(8):
                    try: u=minimize(lambda v:-way*np.arctan(z(v)),w,method="SLSQP",constraints=[dict(type="ineq",fun=lambda v:-g(v),jac=lambda v:-dg(v))],options=dict(maxiter=300,ftol=1e-15)).x
                    except Exception: break
                    if not np.all(np.isfinite(u)) or not np.isfinite(g(u)): break
                    if g(u)>0:
                        a,b=0.,1.
                        for _ in range(60): c=.5*(a+b); a,b=(c,b) if g(c*u)<=0 else (a,c)
                        u=a*u
                    new=way*z(u); old=top; 
                    if new>top: top=new
                    if new<=way*z(w)+1e-12 and _: break
                    w=u*(1-1e-10)
            ends.append(way*top)
        got=norm.ppf(v); 
        print(json.dumps(dict(k=[j,age],path=ns["path"],on=on,bd=bd,z=got.tolist(),zc=z(np.zeros(p)),true=ends,t=round(t,2))),file=out,flush=True)
