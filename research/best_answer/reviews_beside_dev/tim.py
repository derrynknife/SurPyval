import numpy as np,time,warnings; warnings.simplefilter("ignore")
from surpyval import CrowAMSAA; from surpyval.recurrent import ProportionalIntensityNHPP
r=np.random.default_rng(8920)
for G in (20,200,2000):
  for sc in (1.,1e-6,1e8):
    T=(5+r.weibull(2,G)*50)*sc; c=(r.random(G)<.3).astype(int); z=(np.arange(G)%2)[:,None]*1.
    for nm,f in (("CA",lambda fr:CrowAMSAA.fit(T,np.arange(G),c,**fr)),("PI",lambda fr:ProportionalIntensityNHPP.fit(T,z,i=np.arange(G),c=c,baseline=CrowAMSAA,**fr))):
        t=time.time()
        try: m=f(dict(frailty="gamma")); s=(m.maximum,round(m.theta,3))
        except Exception as e: s=type(e).__name__
        print(G,sc,nm,s,round(time.time()-t,2),flush=True)
