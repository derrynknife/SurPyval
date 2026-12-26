import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy import special as sc
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak
warnings.simplefilter('ignore'); np.seterr(all='ignore')
rng=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); C=collections.Counter(); t0=time.time(); hiw=0
def terms(f,z,k):
    """value, d1, d2 in z"""
    if f=='Weibull':
        e=np.exp(z)
        if k==0: return z-e,1-e,-e
        if k==1: return -e,-e,-e
        h=np.where(e<1e-8,1-e/2,e/np.expm1(e)); return np.where(e<1e-8,z-e/2,np.log(-np.expm1(-e))),h,h*(1-e-h)
    if f=='LogLogistic':
        G,S=sc.expit(z),sc.expit(-z)
        if k==0: return sc.log_expit(z)+sc.log_expit(-z),S-G,-2*G*S
        if k==1: return sc.log_expit(-z),-G,-G*S
        return sc.log_expit(z),S,-G*S
    if k==0: return -z*z/2-.5*np.log(2*np.pi),-z,-1+0*z
    s=1 if k==-1 else -1; u=s*z; l=sc.log_ndtr(u); h=np.exp(-u*u/2-.5*np.log(2*np.pi)-l); return l,s*h,-h*(u+h)
def best(f,X,v,t,hr):
    """X list (kind,d,n); max over (a,b), returns LL, t, dLL/dgamma"""
    def ev(t):
        a,b=t; L=0;g=np.zeros(2);H=np.zeros((2,2)); dg=0
        if not b>0: return -np.inf,g,H,0
        for k,d,n in X:
            w=d+v; w,n=w[w>0],n[w>0]; y=np.log(w); val,d1,d2=terms(f,a+b*y,k)
            L+=n@val; g+=[n@d1,(n*d1)@y]; H+=[[n@d2,(n*d2)@y],[(n*d2)@y,(n*d2*y)@y]]; dg+=-(n*d1*b)@(1/w)
            if k==0: L+=n.sum()*np.log(b)-n@y; g[1]+=n.sum()/b; H[1,1]-=n.sum()/b**2; dg+=n@(1/w)
        return L,g,H,dg
    o=ev(t)
    for _ in range(200):
        try: st=np.linalg.solve(-o[2],o[1])
        except np.linalg.LinAlgError: return None
        if not np.isfinite(st).all(): return None
        gain=st@o[1]
        if gain<1e-22: break
        s=1.
        for _ in range(50):
            q=ev(t+s*st)
            if q[0]>=o[0]+1e-4*s*gain-1e-13*abs(o[0]): break
            s/=2
        else: break
        t=t+s*st; o=q
    for _ in range(3):
        q=ev(t+np.linalg.solve(-o[2],o[1]))
        if np.isfinite(q[0]) and q[0]>=o[0]-1e-10*abs(o[0]): t=t+np.linalg.solve(-o[2],o[1]); o=q
        else: break
    return (o[0],t,o[3]) if o[1]@np.linalg.solve(-o[2],o[1])<1e-16 else None
def sample():
    n=int(rng.choice([3,4,5,8,15,40])); x=rng.weibull(rng.choice([.7,1.2,2.,3.5,9.]),n)*10+3; q=rng.random()
    if q<.3: x=np.round(x)
    elif q<.4: x=rng.choice([1.,2.,3.5,9.],n)
    elif q<.5: x[1]=x[0]+10.**rng.uniform(-8,-2)
    elif q<.6: x=30-x+0*x
    c=np.zeros(n,int); u=rng.random(n); kd=rng.integers(0,4)
    if kd: c[u<.4]=1
    if kd==2: c[u>.8]=-1
    if kd==3: c=np.where(x<np.quantile(x,.4),1,c)
    if not (c==0).any(): c[0]=0
    f=x[c==0].min(); c[(c==-1)&(x<=f)]=0
    w=np.ones(n) if rng.random()<.6 else rng.integers(1,6,n)
    return x,c,w.astype(int)
while time.time()-t0<T:
    f=str(rng.choice(['Weibull','LogNormal','LogLogistic'])); x,c,w=sample(); hr=1. if rng.random()<.7 else float(rng.choice([.4,1.5,6.]))
    try: data=sp.SurpyvalData(x,c=c,n=w)
    except Exception: continue
    fo=highest_peak(getattr(sp,f),data,None,hr)
    C[f,None if fo is None else fo.peaks]+=1
    if fo is not None and fo.peaks>1: print('MANY',f,fo,x.tolist(),c.tolist(),w.tolist(),hr)
    if fo is None: continue
    first=x[c==0].min(); X=[(k,x[c==k]-first,w[c==k].astype(float)) for k in(0,1,-1) if (c==k).any()]
    SH=0.
    if hr!=1 and f=='Weibull': SH=np.log(hr)
    elif hr!=1:
        X=[(k,d,n*(hr if k==1 else 1)) for k,d,n in X]
        X.append((1,x[c==0]-first,w[c==0]*(hr-1.)))
        if hr<1: 
            if f!='Weibull': print('hr<1'); continue
    U=np.ptp(x); d0=X[0][1]; vs=U*np.geomspace(1e3,1e-10,150); y=np.log(d0+vs[0]); sd=max(np.std(y),1e-9); t=np.array([-np.mean(y)/sd,1/sd]); P=[]
    for v in vs:
        y=np.log(d0+v); mm,sd=np.mean(y),max(np.std(y),1e-12)
        if v==vs[0]: z0=np.array([0.,1.])
        o=best(f,X,v,np.array([z0[0]-z0[1]*mm/sd,z0[1]/sd]),hr) or best(f,X,v,np.array([-1-.5*mm/sd,.5/sd]),hr)
        if o is None: P.append(None); continue
        z0=np.array([o[1][0]+o[1][1]*mm,o[1][1]*sd]); P.append(o)
    NN=w.sum()*max(hr,1); keep=[i for i in range(150) if P[i] is not None and abs(P[i][2]*vs[i])>1e-6*NN*max(1,abs(P[i][1][1])*1e-3)]
    if sum(p is None for p in P)>30 or len(keep)<60: C['own failed',sum(p is None for p in P)>30,len(keep)<60]+=1; continue
    vs=vs[keep]; P=[P[i] for i in keep]
    s=[p[2]>0 for p in P]; pk=[i for i in range(len(vs)-1) if s[i] and not s[i+1]]
    inside=[i for i in pk]
    if len(pk)!=fo.peaks and not (fo.peaks==1 and first-fo.gamma>vs[0]): print('PEAKS',f,fo.peaks,len(pk),fo.gamma,x.tolist(),c.tolist(),w.tolist(),hr)
    if s[0]!=fo.rises_from_the_limit and not (fo.peaks and first-fo.gamma>vs[0]): print('START',f,fo,x.tolist(),c.tolist(),w.tolist(),hr)
    if not fo.peaks or not pk: continue
    top=[]
    for i in pk:
        a,b=np.log(vs[i]),np.log(vs[i+1]); t=P[i][1]
        for _ in range(45):
            m=(a+b)/2; o=best(f,X,np.exp(m),t,hr)
            if o is None: break
            t=o[1]; a,b=(m,b) if o[2]>0 else (a,m)
        top.append(o[0] if o else np.nan)
    R=0. if SH else w[c==0].sum()*np.log(hr); top=np.nanmax(top)+R
    if abs(top-fo.log_likelihood)>1e-7*max(1,abs(top)): print('HEIGHT',f,top,fo.log_likelihood,x.tolist(),c.tolist(),w.tolist(),hr)
    for _ in range(3):
        g=first-(first-fo.gamma)*np.exp(rng.normal()*10.**rng.uniform(-6,.3)); q=fo.params+0; q=q*np.exp(rng.normal(size=2)*10.**rng.uniform(-6,-.5))
        z=highest_peak(getattr(sp,f),data,(g,q),hr); L=-float(getattr(sp,f)._neg_ll_func(data,*q,g,0.,1.,hr=hr))
        C['off '+('None' if z.short_by is None else 'given')]+=1
        if z.short_by is not None and z.short_by<top-L-1e-9*max(1,abs(top)): print('SHORT_BY',z.short_by,top-L,f,g,q,x.tolist(),c.tolist(),w.tolist(),hr)
print(sys.argv[1],sorted(C.items(),key=str))
