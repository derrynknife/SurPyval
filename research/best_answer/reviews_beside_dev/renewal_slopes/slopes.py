"""The slopes the bounds take beside Richardson differences, near and far from the fit"""
import sys; sys.argv=['x','/dev/null','0','1','0']; exec(open('rs/run.py').read()); warnings.simplefilter('ignore'); np.seterr(all='ignore')
W={}; z=0
for j in range(300,420):
    D,f,R=fit(j)
    try: M=f()
    except Exception: continue
    S=M._neg_ll_slopes(); F=M._neg_ll; at=np.array(M._mle_values(),float); r=np.random.default_rng(j); lo,hi=np.array([(-np.inf if a is None else a,np.inf if b is None else b) for a,b in M._parameter_bounds()]).T
    if S is None: W[R['D']]='none'; continue
    for sp_ in (.05,.5,2.):
        for _ in range(4):
            t=at*np.exp(sp_*r.normal(size=at.size)); t[0]=np.clip(t[0]+sp_*abs(r.normal())*.2,max(lo[0],1e-3),min(hi[0]-1e-3,1e3)); v=float(F(t)); g=S(t)
            if not np.isfinite(v) or v>1e6: continue
            for k in range(t.size):
                d=[]
                for h in (2e-4,1e-4): e=np.zeros(t.size); e[k]=h*abs(t[k]); d.append((float(F(t+e))-float(F(t-e)))/(2*e[k]))
                w=(4*d[1]-d[0])/3; sc=max(abs(w)*abs(t[k]),1e-3*max(1,abs(v))); er=abs(g[k]-w)*abs(t[k])/sc
                if np.isfinite(er) and abs(d[0]-d[1])*abs(t[k])/sc<1e-4: 
                    if er>W.get(R['D'],(0,))[0]: W[R['D']]=(er,j,k,t.tolist(),g[k],w)
                else: z+=1
for k,v in W.items(): print(k,v)
print('left out',z)
