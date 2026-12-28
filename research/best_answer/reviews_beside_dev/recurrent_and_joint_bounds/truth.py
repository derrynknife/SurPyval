"""The true end of an induced bound, apart from the package's search: the extreme of z over the region by many constrained climbs in the whitened coordinates, ended by Newton's steps on the conditions."""
import json,sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); from scipy.optimize import minimize,least_squares; from scipy.stats import chi2,norm; from surpyval.degradation import DegradationAnalysis as D; from surpyval.degradation._induced_lr import InducedFit
src=open("rb/run.py").read().split('if WHAT=="deg":')[1].split("        for age in")[0].split("for j in range(P,80,Q):\n")[1]; import textwrap; src=textwrap.dedent(src.split("        try: m=")[0])
A,B=[{json.dumps((d:=json.loads(s))["key"]):d for s in open(f"rb/deg_{t}.jl")} for t in("rbb","rb")]
todo=json.load(open("rb/short.json"))[:12]+[[0.,k,s] for k,s in(([39,"quadratic",8,3,.0554,2500.],1),([39,"quadratic",8,3,.0554,1500.],-1),([51,"quadratic",4,3,.8261,900.],-1),([24,"linear",15,12,.0011,2500.],0),([43,"quadratic",8,6,.002,900.],0),([23,"quadratic",4,12,.0156,2500.],1))]
for v,key,s in todo:
    j,age=key[0],key[-1]; ns=dict(np=np,j=j); exec(src,ns); kept=[]; reg=InducedFit.region
    def keep(self): kept.append(self); return reg(self)
    InducedFit.region=keep; al=(.05,.2,.01)[j%3]; bd=("two-sided","two-sided","lower","upper")[(j//4)%4]; on=("ff","sf")[j%2]
    if s==0: s=1 if bd=="upper" else -1
    m=D.fit(ns["t"],ns["y"],ns["i"],threshold=ns["th"],path=ns["path"]); m.induced_cb(age,on=on,alpha_ci=al,bound=bd); InducedFit.region=reg; f=kept[-1]
    xt=np.asarray([m.path.transform(age)] if hasattr(getattr(m,"path",None),"transform") else [age],float)
    try: row=f.design_at(xt)[0]
    except Exception: row=f.design_at(np.array([age]))[0]
    best=f.neg_ll(f.theta); H=f._hessian(f.theta); dg0=np.sqrt(np.maximum(np.abs(np.diag(H)),1e-12*np.abs(np.diag(H)).max())); e,V=np.linalg.eigh(H/np.outer(dg0,dg0)); S=(V/np.sqrt(np.maximum(e,1e-3*e.max())))/dg0[:,None]; half=chi2.ppf(1-al if bd=="two-sided" else 1-2*al,1)/2; p=f.theta.size
    z=lambda w:float(f.z(f.theta+S@w,row[None,:])[0]); g=lambda w:f.neg_ll(f.theta+S@w)-best-half; dg=lambda w:S.T@f.neg_ll_grad(f.theta+S@w)
    key2=json.dumps(key); pos=0 if bd!="two-sided" or s<0 else 1; old,new=[float(norm.ppf(X[key2]["v"][pos])) for X in(A,B)]
    zz=z(np.zeros(p)); 
    # z's own sense: of ff at the threshold it may be the other way
    for flip in(1,-1):
        r=np.random.default_rng(1); top=-np.inf
        for q in range(24):
            w0=r.normal(size=p); w0*=np.sqrt(2*half)*.5/np.linalg.norm(w0); w0=w0 if q else np.zeros(p)
            try: u=minimize(lambda w:-flip*z(w),w0,method="SLSQP",constraints=[dict(type="ineq",fun=lambda w:-g(w),jac=lambda w:-dg(w))],options=dict(maxiter=500,ftol=1e-13))
            except Exception: continue
            w=u.x
            if not np.isfinite(g(w)): continue
            if g(w)>0:                                   # back into the region
                a,b=0.,1.
                for _ in range(60): c=.5*(a+b); a,b=(c,b) if g(c*w)<=0 else (a,c)
                w=a*w
            for _ in range(6):
                try: u=minimize(lambda v:-flip*z(v),w*(1-1e-9),method='SLSQP',constraints=[dict(type='ineq',fun=lambda v:-g(v),jac=lambda v:-dg(v))],options=dict(maxiter=500,ftol=1e-15))
                except Exception: break
                if g(u.x)<=1e-12 and flip*z(u.x)>flip*z(w)+1e-12: w=u.x
                else: break
            top=max(top,flip*z(w))
        if flip==1: up=top
        else: dn=-top
    print(key,on,bd,al,"side",s,"| z old %.9f new %.9f"%(old,new),"| extremes found by hand %.9f %.9f"%(dn,up),flush=True)
