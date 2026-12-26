import sys,time,warnings,collections,numpy as np,surpyval as sp,mpmath as mp
warnings.simplefilter('ignore'); np.seterr(all='ignore')
from surpyval.univariate.parametric import _mixture_proof as M,_mixture_peak as K
from scipy.special import logsumexp
rng=np.random.default_rng(int(sys.argv[1]));T=float(sys.argv[2]);what=sys.argv[3];t0=time.time();C=collections.Counter()
if what=='laws':
    G={'smallest':lambda z:mp.log(-mp.expm1(-mp.exp(z))),'normal':lambda z:mp.log(mp.erfc(-z/mp.sqrt(2))/2),'logistic':lambda z:-mp.log(1+mp.exp(-z))}
    g={'smallest':lambda z:z-mp.exp(z),'normal':lambda z:-z*z/2,'logistic':lambda z:-z-2*mp.log(1+mp.exp(-z))}
    S={'smallest':lambda z:-mp.exp(z),'normal':lambda z:G['normal'](-z),'logistic':lambda z:G['logistic'](-z)}
    F={(l,0):g[l] for l in g}|{(l,-1):G[l] for l in G}|{(l,1):S[l] for l in S}
    F|={('largest',0):lambda z:g['smallest'](-z),('largest',1):lambda z:G['smallest'](-z),('largest',-1):lambda z:S['smallest'](-z)}
    while time.time()-t0<T:
        for (l,k),f in F.items():
            lo=rng.normal()*4; hi=lo+rng.exponential(1.); z=rng.uniform(lo,hi); b=K._bounds(l,np.array([k]),np.array([lo]),np.array([hi]))
            for i in(1,2,3):
                C[l,k]+=1; d=abs(float(mp.diff(f,mp.mpf(z),i)))
                if d>float(b[i-1][0])*(1+1e-9)+1e-12: print('LAW',l,k,i,z,d,b[i-1])
if what=='D':
    while time.time()-t0<T:
        f=str(rng.choice(['Exponential','Rayleigh','Geometric','Poisson'])); m=int(rng.integers(3,25)); x=rng.exponential(10.**rng.uniform(-3,3,m)); n=rng.integers(1,300,m)
        if f in('Geometric','Poisson'): x=np.round(x)+(f=='Geometric')
        lo,hi=x.copy(),x.copy()
        if f!='Poisson': u=rng.random(m); hi[u<.2]=np.inf; lo[(u>.2)&(u<.35)]=0; hi[(u>.35)&(u<.5)]+=np.ceil(30*rng.random())
        d=sp.SurpyvalData(xl=lo,xr=hi,n=n) if f!='Poisson' else sp.SurpyvalData(x,n=n); R=M._rows_of(getattr(sp,f),d)
        if R is None: continue
        k=int(rng.integers(1,4)); u=-np.log(np.maximum(rng.choice(np.maximum(R.x,1e-2),k),1e-3))+rng.normal(size=k) if f!='Poisson' else np.log(rng.choice(x+.5,k))+rng.normal(size=k)*.3; w=rng.dirichlet(np.ones(k)); t=M._terms_of(R,np.log(w),u)
        if not np.isfinite(t.log_n).all() or t.log_n.max()>200: continue
        a=rng.uniform(u.min()-3,u.max()+3,12); h=10.**rng.uniform(-4,.3,12); top=t.bend(a-h,a+h)
        for j in range(6):
            p=a+h*rng.uniform(-1,1,12); s=1e-4; b2=(t.at(p+s)[1]-t.at(p-s)[1])/2/s; big=np.sum(np.exp(R.log_parts(p)+t.log_n)*(1+R.k+np.exp(p)[:,None]*np.where(np.isfinite(R.until),R.until,R.x))**2,1); C['bend']+=12
            if np.any(b2>top+1e-5*big+1e-6): print('D BEND',f,(b2-top).max(),big.max())
        for up in(False,True):
            e=rng.uniform(u.min()-6,u.max()+6); v=t.beyond(e,up)
            if np.isfinite(v):
                p=e+(1 if up else -1)*np.r_[0,rng.exponential(3,12)]; C['beyond']+=13
                val,_,sz=t.at(p)
                if np.any(val>v+1e-10*sz): print('BEYOND',f,up,val.max(),v)
if what=='circle':
    while time.time()-t0<T:
        f=str(rng.choice(['Weibull','LogNormal','LogLogistic','Normal','Logistic','Gumbel','GumbelLEV'])); m=int(rng.integers(15,70)); x=np.where(rng.random(m)<.5,rng.weibull(2,m)*5+1,rng.weibull(4,m)*30+5); c=np.zeros(m,int); q=rng.random(m); c[q<.15]=1; c[q>.9]=-1
        D=sp.SurpyvalData(x,c=c); d=getattr(sp,f)
        try: z=sp.MixtureModel.fit(x,c=c,dist=d,m=2)
        except Exception: continue
        P=K.peak_beside(d,D,z.w,z.params); C['peak',P is not None]+=1
        if P is None: continue
        R=K._rows_of(d,D); p0=np.array([R.to(*(float(v) for v in p)) for p in P.params]); t=np.concatenate([np.log(P.w),p0[:,0],p0[:,1]])
        for off in(0,1e-6,1e-5,1e-4,1e-3,1e-2):
            tt=t.copy()
            H=K._at(R,tt,2)[7]; S=np.linalg.inv(np.linalg.cholesky(H)).T
            if off: dd=rng.normal(size=5); tt[1:]+=S@(dd/np.linalg.norm(dd)*off)
            fo,_=K._short_by(R,tt,2); C['off',off,fo is not None]+=1
            if fo is None: continue
            H=K._at(R,tt,2)[7]; S=np.linalg.inv(np.linalg.cholesky(H)).T; rad=fo[1]
            for _ in range(12):
                e=rng.normal(size=5); e/=np.linalg.norm(e); q=tt.copy(); q[1:]+=S@(rad*e); g=S.T@K._at(R,q,2)[6][1:]
                C['dir']+=1
                if g@e>0: print('OUTWARD',f,off,rad,g@e)
                r2=tt.copy(); r2[1:]+=S@(rad*rng.random()*e); ev=np.linalg.eigvalsh(S.T@K._at(R,r2,2)[7]@S)[0]
                if ev<=0: print('CURVES UP',f,off,rad,ev)
print(what,sorted(C.items(),key=str))
