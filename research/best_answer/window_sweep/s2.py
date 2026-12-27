from sweep import *
import surpyval as sp,sys
import surpyval.life_models as L
def reg(f,Z,center=False,**kw):
    def g(d):
        m=f.fit(d["x"],Z=Z,**{k:v for k,v in d.items() if k!="x"},**kw)
        p=np.asarray(m.params,float)
        ll=None
        try:
            float(f.neg_ll(m.data,*p)); ll=lambda q:-f.neg_ll(m.data,*q)
        except Exception:
            try: float(m.with_params(p).neg_ll()); ll=lambda q:-m.with_params(q).neg_ll()
            except Exception: pass
        n=[] if ll is not None else [m.neg_ll()] if hasattr(m,"neg_ll") else [m.log_likelihood] if hasattr(m,"log_likelihood") else []
        return m,np.r_[p,np.ravel(n)],ll,p
    return g
D=["Weibull","Exponential","LogNormal","Gumbel","Gompertz","LogLogistic","Gamma","Normal"]
job=[]
for F in("PH","AFT","PO","AH","Distributional","MixtureCure","PromotionTimeCure","PromotionTime","ZeroInflated","Frailty","Equivalence","ServiceAgeing"):
    for d in D:
        try: f=getattr(sp,F)(getattr(sp,d))
        except Exception as e: job.append((f"{F}({d})",e)); continue
        job.append((f"{F}({d})",f))
for lm in("Power","InversePower","Exponential","InverseExponential","Eyring","Linear"):
    for d in("Weibull","LogNormal","Normal"):
        try: job.append((f"AcceleratedLife({d},{lm})",sp.AcceleratedLife(getattr(sp,d),getattr(L,lm))))
        except Exception as e: job.append((f"AL({d},{lm})",e))
for nm in("RoystonParmarPH","RoystonParmarPO"): job.append((nm,getattr(sp,nm)))
pick=sys.argv[1].split(",")
for nm,f in job:
    if nm.split("(")[0] not in pick: continue
    if isinstance(f,Exception): say(nm,"-","n/a",str(f)[:120]); continue
    for kind in("L","R"):
        A,B,Z=rows(kind)
        z=Z[:,:1] if nm[0:3]!="Acc" else (300+40*Z[:,:1])
        kw={}
        if nm.startswith("Frailty"): kw=dict(groups=np.arange(len(z))%6)
        both(nm,kind,reg(f,z,**kw),A,B,tol=3e-3)
        if nm=="PH(Weibull)" or nm=="AFT(LogNormal)":
            both(nm+" w=",kind,reg(f,z,w=np.linspace(.5,1.5,len(z))),A,B,tol=3e-3); both(nm+" center",kind,reg(f,z,center=True),A,B,tol=3e-3)
            both(nm+" fixed",kind,reg(f,z,fixed={"beta" if "Weib" in nm else "sigma":1.4}),A,B,tol=3e-3)
            both(nm+" penalised",kind,reg(f,z,penalizer=.1),A,B,tol=3e-3)
