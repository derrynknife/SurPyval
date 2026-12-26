import sys,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _generalized_gamma_censored as G
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._maximum_on_request import shown
np.seterr(all='ignore'); C=collections.Counter(); T=time.time(); s=0; tt=[]; ex=[]
d=sp.SurpyvalData([5,5,5],[-1,1,-1]); print('one age, left and right:',shown(sp.GeneralizedGamma,d,(1.,1.,.5)))
while time.time()-T<50:
    rng=np.random.default_rng([919,s]); s+=1; N=int(rng.choice([6,8,10,15,30])); x=rng.weibull(2,N); c=(rng.random(N)<.3).astype(int); d=sp.SurpyvalData(x,c)
    r=failure_ranges(sp.GeneralizedGamma,d)
    if not c.any() or meeting_time(r) is not None: continue
    D=G.scaled(*r); t=time.time(); v=G.exists(D); tt.append(time.time()-t); C['exists',v.exists]+=1
    if v.exists is not False: continue
    q=np.r_[-np.geomspace(20,.05,50),0,np.geomspace(.05,20,50)]; st=G.climb(G._LAW,D.rows,np.array([0.]),np.array([1.]),np.array([0.]))
    a,b=G._moved(np.zeros(101),np.repeat(st.rho,101),np.repeat(st.a,101),q); cu=(G.cut_off(D.rows,G.GENERALIZED_GAMMA),G.cut_off(D.rows.mirrored(),G.GENERALIZED_GAMMA)); a,b=G._near_the_cut(D.rows,q,a,b,cu)
    L=G.climb(G._LAW,D.rows,q,a,b,200).value; pk=[i for i in range(3,98) if L[i]>L[i-1]+1e-7 and L[i]>L[i+1]+1e-7]
    if not pk: C['refused, no inner peak']+=1; continue
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try: m=sp.GeneralizedGamma.fit(d); out='fitted '+m.maximum
        except Exception as e: out='refused'
    C['inner peak: '+out]+=1
    if len(ex)<2: ex.append((x.round(4).tolist(),c.tolist(),'peak at Q',float(q[pk[0]]),'below the limit by',float(max(z.value for z in cu)-L[pk[0]]),out,[str(w.message)[:120] for w in W]))
print(s,dict(C),'exists(): median %.2f s, most %.2f s'%(np.median(tt),max(tt))); [print('  ',e) for e in ex]
