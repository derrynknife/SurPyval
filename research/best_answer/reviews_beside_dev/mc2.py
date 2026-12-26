import warnings,time,numpy as np; warnings.simplefilter("ignore")
from surpyval import CrowAMSAA; from surpyval.recurrent import RecurrentCoxFrailty
r=np.random.default_rng(8940)
def say(n,m):
    t=time.time(); 
    try: e=m.maximum_exists; q=m.maximum_check(); print(n,m.maximum,"exists",e,"|",str(q).replace("\n"," ")[:230],"%.1fs"%(time.time()-t),flush=True)
    except Exception as ex: print(n,type(ex).__name__,str(ex)[:200],"%.1fs"%(time.time()-t),flush=True)
for G in (1000,3000):
    n=r.negative_binomial(2,.3,G); x=np.concatenate([np.r_[np.sort(r.uniform(0,50,k)),50.] for k in n]); i=np.repeat(np.arange(G),n+1); c=np.concatenate([np.r_[np.zeros(k,int),1] for k in n]); 
    for fr in ("gamma","lognormal","inverse_gaussian"): say("ordinary G=%d %s"%(G,fr),CrowAMSAA.fit(x,i,c,frailty=fr))
for G in (100,300,500,700,1000,1500):
  for k in range(3):
    T=5+r.weibull(2,G)*50; c=(r.random(G)<.3).astype(int); m=CrowAMSAA.fit(T,np.arange(G),c,frailty="gamma"); q=m.maximum_check(); s=str(q); print("end",G,round(m.theta,3),m.maximum,m.maximum_exists,s.split("Answer")[1].split("\n")[0], s.split("exists:")[1].split("\n")[0], s.split("Why")[1][:200].replace("\n"," ") if "Why" in s else "",flush=True)
