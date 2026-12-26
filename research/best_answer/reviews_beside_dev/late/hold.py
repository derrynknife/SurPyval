"""Silent fits far out: the best with the hazards held f times higher (Exponential: the rate; Weibull: the scale), theta and the shape free. No lower than the fit = ran off."""
import json,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
src=open("off.py").read(); src=src[src.index("T0="):src.index("for si,")]; exec(src); S={a[0]:a[1:] for a in sets}
for i in (0,1):
    for r in map(json.loads,open(f"o_late_{i}.jsonl")):
        if len(r)<9 or r[1]!=1. or r[4]=="unverified" or r[2] not in("Exponential","Weibull") or r[3]=="CR" or r[5]<5 or r[4]=="no finite maximum": continue
        from scipy.optimize import minimize
        x,g,tl=S[r[0]]; d=getattr(sp,r[2]); p=np.array(r[7]); F=FrailtyFitter.create(d,r[3]); m=F.fit(x,groups=g,tl=tl); D=m._fit_data
        nl=lambda q:float(F._neg_ll_of(np.asarray(q,float),D,0)); out=[]
        assert abs(nl(p)-r[6])<1e-6,(nl(p),r[6])
        for f in (10,1e3,1e6):
            best=np.inf
            for t0 in (p[-1],p[-1]*f,.1,1.):
                if r[3]=="positive_stable" and not 0<t0<1: continue
                if r[2]=="Exponential": h=lambda v:nl([p[0]*f,1/(1+np.exp(-v[0])) if r[3]=="positive_stable" else np.exp(v[0])]); v0=[np.log(t0/(1-t0)) if r[3]=="positive_stable" else np.log(t0)]
                else:
                    A=p[0]**-p[1]*f if 0 else None; L=-p[1]*np.log(p[0])+np.log(f)
                    h=lambda v:nl([np.exp(-L/np.exp(v[1])),np.exp(v[1]),1/(1+np.exp(-v[0])) if r[3]=="positive_stable" else np.exp(v[0])]); v0=[np.log(t0/(1-t0)) if r[3]=="positive_stable" else np.log(t0),np.log(p[1])]
                g_=lambda v:(lambda y:y if np.isfinite(y) else 1e10)(h(v)); best=min(best,minimize(g_,v0,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=3000)).fun)
            out.append("%.6f"%-best)
        print(r[0],r[2],r[3],r[4],"warned" if any("aximum" in w for w in r[8]) else "SILENT","H %.3g theta %.3g ll %.6f"%(r[5],p[-1],-r[6]),"| best with H x10, x1e3, x1e6:",*out,"RISES" if float(out[2])>-r[6]+1e-7 else "",flush=True)
