import sys,time,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _generalized_gamma_censored as G,_expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._shape_profile import scaled,climb
np.seterr(all='ignore'); fam,kind,s0=sys.argv[1],sys.argv[2],int(sys.argv[3]); T=time.time(); s=s0; tot=0; hist={}; out={}; low=[]; ex=[]
while time.time()-T<52:
    rng=np.random.default_rng([2626,s]); s+=1; N=int(rng.integers(4,14)); x=np.round(np.exp(rng.normal(0,1,N)*rng.choice([.4,1,2])),3)+.001
    if rng.random()<.4: x=np.round(np.r_[x,x[0]*(1+rng.uniform(0,.02,4))],4); N=len(x)
    c=np.zeros(N,int) if kind=='exact' else rng.choice([0,0,1,-1,2] if kind=='any' else [0,1],N); hi=np.where(c==2,np.round(x*1.5,3)+.001,x); n=rng.integers(1,9,N)
    r=failure_ranges(sp.GeneralizedGamma,sp.SurpyvalData(np.column_stack([x,hi]),c,n))
    if not len(r.start) or meeting_time(r) is not None or (r.one_sided and not chance_rises('log',r)): continue
    D=scaled(*r); R=D.rows; tot+=1
    if fam=='GG':
        q=np.r_[-np.geomspace(12,.05,45),0,np.geomspace(.05,12,45)]; st=climb(G._LAW,R,np.zeros(1),np.ones(1),np.zeros(1)); a,b=G._moved(np.zeros(91),np.repeat(st.rho,91),np.repeat(st.a,91),q)
        cu=(G.cut_off(R,G.GENERALIZED_GAMMA),G.cut_off(R.mirrored(),G.GENERALIZED_GAMMA)); S=G._shapes(R,q,a,b,3e-4,cu)
    else:
        q=np.r_[np.arange(-8,6,.2),np.geomspace(6,140,30)]; st=climb(E.LAW,R,np.zeros(1),np.ones(1),np.array([float(np.mean(np.r_[R.x,R.r,R.l,R.s,R.e]))])); S=E._path(R,q,(0.,float(st.rho[0]),float(st.a[0])),3e-4)
    lo,up=S.low,np.where(np.isfinite(S.high),S.high,np.inf); k=0; i=0; pk=[]; m=len(q)
    # certified peaks: a value above the ceilings at a shape before and one after it
    cur=0; want='up'; last=up[0]; best=-np.inf
    for j in range(m):
        if want=='up':
            last=min(last,up[j])
            if lo[j]>last+1e-6: want='down'; best=lo[j]; at=j
        else:
            if lo[j]>best: best=lo[j]; at=j
            if up[j]<best-1e-6: pk.append((round(float(q[at]),3),float(best))); want='up'; last=up[j]
    hist[len(pk)]=hist.get(len(pk),0)+1
    if len(pk)>1:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); FF=sp.GeneralizedGamma if fam=='GG' else sp.ExpoWeibull
            try: mm=FF.fit(np.column_stack([x,hi]),c,n); v=D.on_the_ages(max(b for _,b in pk))
            except Exception as e: res='refused'
            else: res=mm.maximum+(' LOWER PEAK' if -mm.neg_ll()<v-1e-4 else ' best')
        out[res]=out.get(res,0)+1
        if 'LOWER' in res: low.append((s-1,x.tolist(),c.tolist(),n.tolist(),pk,mm.params.tolist(),-mm.neg_ll(),v,mm.maximum))
        ex.append((s-1,x.tolist(),c.tolist(),n.tolist(),pk,'lowest ceiling between',float(min(up[(q>pk[0][0])&(q<pk[1][0])]))))
print(fam,kind,'samples',tot,'certified inner peaks:',dict(sorted(hist.items()))); print('   the fits:',out); [print('   lower:',e) for e in low[:2]]; [print('  ',e) for e in sorted(ex,key=lambda e:len(e[1]))[:2]]
