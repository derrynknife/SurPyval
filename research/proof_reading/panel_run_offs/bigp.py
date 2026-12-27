"""Time and answer at ordinary sizes, and with covariates and hidden-free fits; fast rates with many units."""
import sys,time,numpy as np,surpyval as sp,warnings
for n,sc,cov in ((300,.6,0),(300,8.,0),(3000,.6,0),(3000,8.,0),(1000,30.,0),(300,.6,1),(300,20.,1)):
    r=np.random.default_rng([7,n,int(sc*10)]); tr=[(0,1),(1,0),(1,2),(2,0)]; Q={0:[(1,.7*sc)],1:[(0,.4*sc),(2,.5*sc)],2:[(0,.6*sc)]}; X,S,I,Z=[],[],[],[]
    for u in range(n):
        s=0; now=0.; z=float(r.integers(0,2))
        for v in np.cumsum(r.uniform(.5,1.5,5)):
            while True:
                q=sum(a for _,a in Q[s]); w=r.exponential(1/q)
                if now+w>v: now=v; break
                now+=w; s=int(r.choice([a for a,_ in Q[s]],p=[b/q for _,b in Q[s]]))
            X.append(round(float(v),3)); S.append(s); I.append(u); Z.append(z)
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.PanelMultiState.fit(X,S,I,transitions=tr,**({"Z":np.array(Z)[:,None]} if cov else {})); a=(m.maximum,float(m.neg_ll()),np.round(np.ravel(m.params),3).tolist())
        except Exception as e: a=(type(e).__name__,str(e)[:100])
    print(n,"rates x",sc,"cov" if cov else "",a,round(time.time()-t,1),"s",[str(k.message)[:80] for k in w],flush=True)
