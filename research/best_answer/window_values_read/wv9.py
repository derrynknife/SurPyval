# the profile of sigma in 60 digits at the ends that differ
import pickle,sys,numpy as np; src=open("../wv1.py").read().split("f=F.ll_far_out")[0]; exec(src); mp.mp.dps=60
from scipy.stats import chi2; from scipy.optimize import minimize_scalar
for s in (17,24,29):
    O,_=pickle.load(open("../wv7_%d.pkl"%(s%4),"rb")); (nm,kw,y),((v,*_),(w,*_))=O[s]; D=getattr(sp,nm); m=D.fit(y,**kw); d=sp.SurpyvalData(y,c=kw["c"],t=np.c_[np.full(len(y),kw.get("tl",-np.inf)),np.full(len(y),kw["tr"])]); al=[.05,.2,.01][s%3]; crit=chi2.ppf(1-al,1)
    e=lambda mu,sg: float(exact(nm,(mu,sg),d,0.,1.))
    best=e(*m.params); print(s,nm,kw,"al",al,m.maximum,"params",m.params,"exact nll",best,"package",float(m.neg_ll()))
    for lab,sg in(("new",v["sigma"][0]),("old",w["sigma"][0])):
        c=[]
        for lo,hi in((-60,40),(-1e4,1e4),(-1e7,1e7)):
            g=np.linspace(lo,hi,81); z=[e(q,sg) for q in g]; i=int(np.nanargmin(z)); r=minimize_scalar(lambda q:e(q,sg),bounds=(g[max(i-1,0)],g[min(i+1,80)]),method="bounded",options=dict(xatol=1e-10)); c.append((r.fun,r.x))
        b=min(c); print("   ",lab,sg,"profile nll",b,"deviance beside the fit",2*(b[0]-best),"crit",crit)
