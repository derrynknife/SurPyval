"""Climbs to true peaks of two- and three-Weibull mixtures on nasty data; the largest b*delta/(nu+2.7) (failures alone) and b*d/L (running units).  SEED SECONDS KIND"""
import sys,time,numpy as np; from scipy.optimize import minimize
r=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); kind=sys.argv[3]; t0=time.time(); rec=[]; cnt=0; viol=[]; sets=0; edge=9
def make():
    N=int(r.integers(3,14)); k=r.integers(6)
    if k==0: y=np.log(r.weibull(1.5,N)*10)
    elif k==1: y=np.r_[np.log(r.weibull(3,N//2+1)),np.log(r.weibull(3,N//2+1)*10**r.uniform(1,5))]        # two scales far apart
    elif k==2: y=np.r_[-r.uniform(2,12),np.log(r.weibull(3,N))]                                              # one early failure
    elif k==3: c=r.normal(size=max(2,N//3)); y=np.concatenate([c,c+10.**r.uniform(-5,-1,len(c)),c-10.**r.uniform(-4,-.5,len(c))])  # near ties
    elif k==4: y=np.arange(N)*1.+r.normal(size=N)*r.choice([0,1e-3,.1])                                      # an even ladder
    else: y=np.log(r.weibull(1.2,N)*10); y=np.r_[y,y[:2]+10.**r.uniform(-4,-1)]
    y=np.unique(np.round(y,9)); n=np.ones(len(y))
    if r.random()<.5: n=r.choice([1,1,1,2,3,8,30],len(y)).astype(float)
    m=np.zeros(len(y))
    if kind=="run":
        f=r.random(len(y))<.35; m[f]=r.choice([1,1,2,10,200],f.sum()); g=f&(r.random(len(y))<.7); n[g]=0
        if r.random()<.5: y=np.r_[y,y[-1]+r.exponential(.5)+1e-3]; n=np.r_[n,0]; m=np.r_[m,r.choice([1,5,100])]
        if (n>0).sum()<2: return None
    return y,n,m
while time.time()-t0<T:
    o=make()
    if o is None or len(o[0])<2: continue
    y,n,m=o; sets+=1; K=2 if r.random()<.75 else 3; g=np.diff(y); d=g.min(); s0=np.ptp(y); M=len(y)
    def nll(v,grad=True):
        lw=np.r_[0,v[:K-1]]; lw=lw-np.logaddexp.reduce(lw); lb=v[K-1:2*K-1]; c=v[2*K-1:]   # z=b*y-c, c=b*a
        b=np.exp(lb)[:,None]; z=b*(y-ref[:,None])-c[:,None]; x=np.exp(np.minimum(z,690)); hf=lb[:,None]+z-x; hs=-x
        A=lw[:,None]+hf; Fm=np.logaddexp.reduce(A,0); R=np.exp(A-Fm); B=lw[:,None]+hs; Sm=np.logaddexp.reduce(B,0); Q=np.exp(B-Sm)
        val=-(n@Fm+m@Sm); t=b*(y-ref[:,None]); gc=(R*n*-(1-x)-0).sum(1)+(Q*m*x).sum(1); gb=(R*n*(1+t*(1-x))).sum(1)-(Q*m*t*x).sum(1); e=(R*n).sum(1)+(Q*m).sum(1); gw=e-(n.sum()+m.sum())*np.exp(lw)
        G=-np.r_[gw[1:],gb,gc]; return (val,G) if np.isfinite(val) and np.isfinite(G).all() else (1e300,np.zeros(len(v)))
    for _ in range(14):
        ref=r.choice(y,K); i=int(r.integers(M)); de=min(abs(y[i]-y[j]) for j in range(M) if j!=i)
        b0=np.array([r.uniform(.8,3.6)/de if r.random()<.6 else np.exp(r.uniform(np.log(1/s0),np.log(3/d))) if j==0 else np.exp(r.uniform(-1,2.5))/s0*2 for j in range(K)]); ref[0]=y[i]
        v=np.r_[r.normal(size=K-1)*2,np.log(b0),r.normal(size=K)*.6]
        q=minimize(nll,v,jac=True,method="BFGS",options=dict(gtol=1e-9,maxiter=500)); v=q.x
        # Newton to the point itself
        for _ in range(12):
            G=nll(v)[1]; h=1e-5; H=np.array([(nll(v+h*e)[1]-nll(v-h*e)[1])/(2*h) for e in np.eye(len(v))]); H=(H+H.T)/2
            try: st=np.linalg.solve(H,G)
            except Exception: break
            if not np.isfinite(st).all() or np.abs(st).max()>.5: break
            v=v-st
            if np.abs(st).max()<1e-10: break
        G=nll(v)[1]
        if np.abs(G).max()>1e-7*(1+n.sum()): continue
        try: ev=np.linalg.eigvalsh(H)
        except Exception: continue
        if ev[0]<1e-6 or np.abs(v).max()>25: continue
        b=np.exp(v[K-1:2*K-1]); a=ref+v[2*K-1:]/b; cnt+=1; edge=min(edge,(b.min()*s0))
        if kind!="run":
            for j in range(K):
                zp=b[j]*(y-a[j]); S=[p for p in range(M) if -1.35<=zp[p]<=.8066]
                if not S: viol.append(("no age",y,n,b,a)); continue
                if not(y[0]<a[j]<y[-1]) or b[j]*s0*np.tanh(b[j]*s0/4)<1: viol.append(("thm2",y,n,b,a))
                for p in S:
                    del_=min(abs(y[p]-y[k]) for k in range(M) if k!=p); nu=max(1,n[p]/min(n[k] for k in range(M) if k!=p)); rec.append((b[j]*del_/(nu+2.7),b[j]*del_,nu))
                    if rec[-1][0]>=1: viol.append(("thm1",rec[-1],y.tolist(),n.tolist(),b,a,ev))
        else:
            n0=min(n[n>0].min(),m[m>0].min() if (m>0).any() else 9e9); nu=n.max()/n0; mm=m.sum(); L=nu+3
            while np.exp(L)<8*mm/n0*L*L: L+=.002
            rec.append((b.max()*d/L,b.max()*d,nu,mm/n0)); fy=y[n>0]
            if rec[-1][0]>=1: viol.append(("thm4",rec[-1],y.tolist(),n.tolist(),m.tolist(),b,a,ev))
            if not (b.min()*(y[-1]-fy[0])>1 and a.min()>fy[0]): viol.append(("edge",y,n,m,b,a))
rec.sort(reverse=True); print(kind,"sets",sets,"peaks",cnt,"largest share of the limit",rec[:4],"smallest b*D %.3f"%edge,"BROKEN",len(viol),viol[:3])
