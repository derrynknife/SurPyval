import sys,time,collections,warnings,numpy as np,mpmath as mp,surpyval as sp
from scipy.optimize import minimize
from surpyval.univariate.parametric import _generalized_f_maximum as F,_beta4_maximum as B4,_generalized_gamma_censored as G
from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
from surpyval.univariate.parametric._shape_profile import scaled
warnings.simplefilter('ignore'); np.seterr(all='ignore'); C=collections.Counter(); which=sys.argv[1]; T=time.time(); s=0
def l1m(a): return np.where(a>-.693,np.log(-np.expm1(np.minimum(a,-1e-300))),np.log1p(-np.exp(a)))
if which=='gf':
    for x in (1e-4,.01,.3,1,5,60): 
        pass
    print('x psi1(x+1) rises:',all(np.diff([float(v*mp.psi(1,v+1)) for v in np.geomspace(1e-4,1e4,60)])>0))
    while time.time()-T<55:
        rng=np.random.default_rng([4343,s]); s+=1; N=int(rng.choice([15,30,60])); y=rng.standard_t(rng.uniform(1.5,6),N)*.4; c=rng.choice([[0],[0,0,1],[0,1,-1,2]][int(rng.integers(0,3))],N); lo=np.exp(y); hi=np.where(c==2,lo*1.6,lo)
        d=sp.SurpyvalData(np.column_stack([lo,hi]),c); r=failure_ranges(sp.GeneralizedF,d)
        if meeting_time(r) is not None: continue
        D=scaled(*r); R=D.rows
        try: m=sp.GeneralizedF.fit(d)
        except Exception as e: C['fit '+type(e).__name__]+=1; continue
        if not np.isfinite(m.params).all(): continue
        v=F.exists(D,m.params); C[v.exists]+=1
        if not v.exists: continue
        val=F._value(R,D,m.params)
        def two(q): # density p(1-p) e^{pz}, e^{-(1-p)z}
            p=1/(1+np.exp(-q[0])); rho=np.exp(q[1]); m0=q[2]
            lf=lambda z:np.where(z<0,p*z,-(1-p)*z)+np.log(p*(1-p))
            LF=lambda z:np.where(z<=0,np.log(1-p)+p*z,np.log1p(-p*np.exp(-(1-p)*np.maximum(z,0)))); LS=lambda z:np.where(z>=0,np.log(p)-(1-p)*z,np.log1p(-(1-p)*np.exp(p*np.minimum(z,0))))
            z=lambda y:rho*(y-m0); t=np.sum(R.n_x*(lf(z(R.x))+q[1]))+np.sum(R.n_r*LS(z(R.r)))+np.sum(R.n_l*LF(z(R.l)))
            a,b=z(R.s),z(R.e); pr=np.where(a>0,np.exp(LS(a))-np.exp(LS(b)),np.exp(LF(b))-np.exp(LF(a))); t+=np.sum(R.n_i*np.log(pr)); return -t if np.isfinite(t) else 1e300
        ages=np.r_[R.x,R.r,R.l,R.e]; best=min((minimize(two,minimize(two,[q,1.,a],method='Nelder-Mead').x,method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-10)).fun for q in (-1.5,0,1.5) for a in np.quantile(ages,[.2,.5,.8])))
        if -best>val: print('*** a two-tailed law above the member by',-best-val,'seed',s-1); C['BAD']+=1
        qs=np.r_[-np.geomspace(30,.03,60),0,np.geomspace(.03,30,60)]; st=G.climb(G._LAW,R,np.zeros(1),np.ones(1),np.zeros(1)); a0,b0=G._moved(np.zeros(121),np.repeat(st.rho,121),np.repeat(st.a,121),qs); g=np.nanmax(G.climb(G._LAW,R,qs,a0,b0,200).value)
        if g>val: print('*** a GeneralizedGamma above by',g-val,'seed',s-1); C['BAD']+=1
    print('GeneralizedF',s,dict(C))
else:
    while time.time()-T<30:
        rng=np.random.default_rng([4545,s]); s+=1; N=int(rng.integers(2,8)); lo=np.round(rng.uniform(1,9,N),int(rng.integers(0,2))); c=rng.choice([0,1,-1,2],N); hi=np.where(c==2,lo+rng.integers(1,4,N),lo); n=rng.integers(1,4,N)
        st=np.where(c==-1,-np.inf,lo); en=np.where(c==1,np.inf,hi); u=B4.unbounded(st,en); C[u]+=1
        ex=c==0
        if u is None or not ex.any(): 
            if ex.any():  # must be bounded: a failure before and one after are needed
                assert en.min()<lo[ex].min() and st.max()>lo[ex].max()
            continue
        # the path of the proof
        sg=1 if u=='a' else -1; S,E=(st,en) if u=='a' else (-en,-st); x1=S[ex].min(); n1=n[ex&(S==x1)].sum(); m=n[(~ex)&(E==x1)].sum(); al=mp.mpf(int(n1))/int(n1+m)/2; b=mp.mpf(float(np.max(np.r_[S[np.isfinite(S)],E[np.isfinite(E)]])))+5; L=[]
        for k in (10,40,160):
            dd=mp.mpf(10)**-k; mp.mp.dps=200; a=mp.mpf(float(x1))-dd; cdf=lambda x: mp.mpf(0) if x<=a else mp.mpf(1) if x>=b else ((x-a)/(b-a))**al
            t=0
            for i in range(N):
                if ex[i]: t+=int(n[i])*(mp.log(al)+(al-1)*mp.log((mp.mpf(float(S[i]))-a)/(b-a))-mp.log(b-a))
                else: t+=int(n[i])*mp.log((cdf(mp.mpf(float(E[i]))) if np.isfinite(E[i]) else 1)-(cdf(mp.mpf(float(S[i]))) if np.isfinite(S[i]) else 0))
            L.append(float(t))
        if not L[0]<L[1]<L[2]: print('*** does not grow',L,S,E,n); C['BAD']+=1
    print('Beta4',s,dict(C))
