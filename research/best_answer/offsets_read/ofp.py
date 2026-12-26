# Offsets: Theorem 9 by itself, on cells that running units' ages are passed in, slope of the profile on both sides of the passing; Theorem 10: where _corner_rises says so, the slope from there to far beyond
import numpy as np,time,sys
exec(open('ofc.py').read().split("while time.time()")[0]); bad10=[0,0,None]; got=[0,0]; early=0
while time.time()-T0<52:
    s_+=1; rng=np.random.default_rng([772,s_]); N=int(rng.choice([4,8,20])); nm=['smallest','logistic','normal'][s_%3]
    d=np.sort(np.r_[0,rng.random(N-2)**rng.choice([1,3]),1.]); m=int(rng.integers(1,4)); d=np.r_[d,-10.**rng.uniform(-4,.5,m)]; k=np.r_[np.zeros(N,int),np.ones(m,int)]
    if rng.random()<.3: d[N-2]=1-10.**rng.uniform(-6,-2.3)
    n=np.r_[rng.integers(1,5,N),rng.integers(1,30,m)].astype(float); R=C._Rows(nm,Iv(d),Iv(n),k); f=k==0; mean,sd=d[f].mean(),d[f].std()+.05
    for ch,cname in ((C._Far,'far'),(C._Near,'near')):
        for w in range(4):
            g=-d[N+int(rng.integers(m))]; at=1/g if ch is C._Far else -np.log(g); h=10.**rng.uniform(-4,-1.2)
            lo,hi=at-h*rng.random(),at+h*rng.random()
            if lo<0 or (ch is C._Far and hi>1): continue
            mid=.5*(lo+hi); 
            try: t=C._solved(R,ch,np.array([[-mean/sd,1/sd]]) if ch is C._Far else np.array([[0.,1.]]),np.array([mid]))
            except np.linalg.LinAlgError: continue
            if not np.all(np.isfinite(t)): continue
            X=C._cells(R,ch,np.array([lo]),np.array([hi]),t); got[0]+=1
            if not X.ok[0]: continue
            got[1]+=1
            for u in np.r_[rng.random(2),(at-lo)/(hi-lo)*(1-10.**rng.uniform(-9,-1,3)),(at-lo)/(hi-lo)*(1+1e-6)]:
                s=lo+(hi-lo)*u
                if not lo<s<hi: continue
                # the slope with every unit ahead of the offset, however near
                y=(np.log1p(s*np.where(1+s*d>0,d,0))/s) if ch is C._Far else np.log(np.where(d+np.exp(-s)>0,d+np.exp(-s),1.)); use=(1+s*d>0) if ch is C._Far else d+np.exp(-s)>0
                q=t[0].copy()
                law,mi=R.law,R.mirror
                for _ in range(60):
                    z=q[0]+q[1]*y; r=(k==1); G=np.zeros(len(d)); K=np.zeros(len(d)); G[f]=law.rho(z[f]); K[f]=law.kappa(z[f],z[f])[0]; H=mi.hazard(-z[r]); G[r]=-H; K[r]=H*mi.excess(-z[r]); G=np.where(use,G,0)*n; K=np.where(use,K,0)*n
                    F=np.array([G.sum(),G@y+n[f].sum()/q[1]]); M=np.array([[K.sum(),K@y],[K@y,K@(y*y)+n[f].sum()/q[1]**2]]); st=np.linalg.solve(M,F); 
                    while q[1]+st[1]<=0: st=st/2
                    q=q+st
                    if np.abs(st).max()<1e-13: break
                if np.abs(F).max()>1e-7: continue
                if ch is C._Far: wv=1+s*np.where(use,d,0); y1=(np.where(use,d,0)/wv-y)/s; own=-(n[f]*d[f]/(1+s*d[f])).sum()
                else: v=np.exp(-s); wv=np.where(use,d+v,1.); y1=np.where(use,-v/wv,0); own=-(n[f]*y1[f]).sum()
                sl=q[1]*(G@y1)+own; inside=np.hypot(*(np.linalg.solve(C._Middle(R,ch,np.array([lo]),np.array([hi]),t).S[0],q-t[0]-C._Middle(R,ch,np.array([lo]),np.array([hi]),t).T[0]*(s-mid))))
                note((cname,nm,'slope'),sl,X.slope[0][0],X.slope[1][0],1e-7*(1+abs(sl)),(s_,lo,hi,s))
    for q in (4.,7.,10.,16.,30.):
        try: up=P._corner_rises(R,q)
        except np.linalg.LinAlgError: continue
        if up:
            S=q*np.exp(np.linspace(0,2.5,12)); S=S[S<250]; tt=np.array([[0.,1.]]); tt=P._path(R,C._Near,S,tt[0]); A=C._point(R,C._Near,tt,S); g=A.slope.mid; ok=np.isfinite(g)&(np.abs(A.F[0].mid)<1e-6); bad10[0]+=int(ok.sum()); bad10[1]+=int(np.sum(g[ok]<0)); 
            if np.any(g[ok]<0): bad10[2]=(s_,q)
            break
print(b,s_,'cells with a unit passed',got[0],'bounded',got[1]); [print(' ',k,'tried %d outside %d by up to %.2e %s'%tuple(v)) for k,v in res.items()]; print('  corner: slopes tried',bad10[0],'falling',bad10[1],bad10[2])
