import numpy as np,surpyval as sp,warnings; I=np.inf; warnings.simplefilter("ignore")
# the smallest plain example found, with counts alone (seed 1 fixed first)
r=np.random.default_rng(1); bad=tot=0; small=None
for k in range(3000):
    m=int(r.integers(3,7)); x=np.round(r.random(m)*8+1,1); c=np.r_[0,0,(r.random(m-2)<.5)*1]; tr=np.where((c==0)&(r.random(m)<.5),np.round(x+r.exponential(1,m)+.1,1),I); n=r.integers(1,10**int(r.integers(1,5)),m)
    try: M=sp.Uniform.fit(x,c=c,n=n,tr=tr,lfp=True)
    except Exception: continue
    if M.optimizer!="closed-form" or not np.isfinite(tr).any(): continue
    tot+=1
    if M.lfp_p<1e-9:
        bad+=1
        if small is None or n.sum()<small[0]: small=(n.sum(),x.tolist(),c.tolist(),n.tolist(),tr.tolist(),M.params.tolist(),M.lfp_p,M.neg_ll(),str(M.maximum))
print("share below 1e-9:",bad,"of",tot,"; smallest",small)
