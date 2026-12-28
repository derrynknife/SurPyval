# draws together beside one by one: laws at random on every transition, plain and with covariates, spreads from small to e^90. seeds first
import sys,time,warnings,collections,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__)
from surpyval.tests.bayes import test_panel_draws_together as T
from surpyval.multistate.panel_bayes import PanelTarget
C=collections.Counter(); W=collections.defaultdict(float); ex={}; end=time.time()+float(sys.argv[1]); tm=[0,0]
P=[sp.Weibull,sp.Exponential,sp.Gamma,sp.LogNormal,sp.LogLogistic,sp.Gompertz,sp.Rayleigh,sp.InverseGaussian,sp.BirnbaumSaunders,sp.ExpoWeibull,sp.GeneralizedGamma,sp.Uniform]
R=[k for k in("WeibullPH","ExponentialPH","WeibullAFT","LogNormalAFT","LogLogisticAFT","GammaAFT","LogLogisticPO","WeibullPO","WeibullAH","ExponentialAH","GompertzPH","RayleighPH","LogNormalPH","GammaPH","WeibullEW") if hasattr(sp,k)]
s=int(sys.argv[2])
while time.time()<end:
    r=np.random.default_rng([148,s]); s+=4; reg=r.random()<.5; tr=T.ONE_WAY if r.random()<.5 else T.BACK; laws=[(getattr(sp,R[int(r.integers(len(R)))]) if reg else P[int(r.integers(len(P)))]) for _ in tr]; name=lambda l:getattr(l,"name",str(l)); 
    try: g=T._target_of.__wrapped__(tuple(tr),tuple(laws),int(r.integers(1000)),units=int(r.choice([8,25])),timed=bool(r.random()<.5),**(dict(Z=True) if reg else {}))
    except Exception as e: C["fit",type(e).__name__]+=1; continue
    for size in(.1,1.,6.,30.,90.):
        th=T.spread(g,24,.1,seed=s); mix=r.random(24)<.5; big=T.spread(g,24,size,seed=s+1); th[mix]=big[mix]
        if r.random()<.3: th[0,int(r.integers(th.shape[1]))]=float(r.choice([0.,np.nan,-1.,1e-320,1e300]))
        t0=time.time(); a=g.log_lik_of_draws(th); t1=time.time(); b=g.log_lik(th); t2=time.time(); tm[0]+=t1-t0; tm[1]+=t2-t1
        fa,fb=np.isfinite(a),np.isfinite(b); both=fa&fb; d=np.abs(a-b)[both]/np.maximum(1,np.abs(b[both])); m=float(d.max(initial=0)); k=("reg" if reg else "plain","spread %g"%size); W[k]=max(W[k],m)
        C[k,"rows"]+=24; C[k,"finite"]+=int(both.sum()); bad=int((fa!=fb).sum()+(a[~fa&~fb]!=b[~fa&~fb]).sum())
        if bad: C[k,"VALUE ON ONE SIDE"]+=bad
        w=int((d>1e-9).sum()); C[k,"apart by >1e-9"]+=w
        if bad or w:
            j=np.flatnonzero((fa!=fb)|(both&(np.abs(a-b)>1e-9*np.maximum(1,np.abs(b)))))
            if len(j): ex.setdefault(tuple(sorted(set(map(name,laws)))),[]).append((s-4,size,[name(l) for l in laws],a[j[0]],b[j[0]],np.round(th[j[0]],6).tolist()))
print("next seed",s,"seconds together %.1f one by one %.1f"%tuple(tm)); [print("  ",k,v) for k,v in sorted(C.items(),key=str)]; print({str(k):"%.1e"%v for k,v in W.items()}); [print(k,len(v),v[0]) for k,v in list(ex.items())[:12]]
