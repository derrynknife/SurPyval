"""How often: every event at the end of its unit's watch (failure-truncated units with one failure each), gamma. Both trees."""
import warnings,numpy as np
from surpyval.recurrent import CrowAMSAA,CoxLewis
for s in range(24):
    r=np.random.default_rng([8801,s]); G=int(r.integers(2,9)); L=np.round(r.uniform(20,100,G),1); ev=r.random(G)<.8; ev[:1]=True
    x,i,c=[],[],[]
    for g in range(G): x.append(L[g]); i.append(g); c.append(0 if ev[g] else 1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=CrowAMSAA.fit(x,i,c,frailty="gamma"); print(s,G,int(ev.sum()),"beta %.4g theta %.4g ll %.4f"%(m.params[1],m.params[2],m.log_likelihood),m.maximum,"warned" if w else "NO WARNING")
        except Exception as e: print(s,G,int(ev.sum()),"refused",str(e)[:60])
