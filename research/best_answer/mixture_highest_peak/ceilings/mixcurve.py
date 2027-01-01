# Curves of critical points over the share w of part 2. At w = 0 part 1 is the best single Weibull and part 2 is at a critical point
# of D = mean(f2/f1), a function of two unknowns. Follow each; where the slope of the likelihood in w is 0 there is a critical point.
import sys,time,numpy as np; sys.path.insert(0,".")
from mixrule import em
PMAX=np.log(15.)
def parts(u,y):
    out=[]
    for j in (1,3):
        b=np.exp(u[:,j])[:,None]; z=b*(y-u[:,j+1][:,None]); e=np.exp(np.where(z.real<300,z,300)); out.append((u[:,j][:,None]+z-e,1+z*(1-e),-b*(1-e)))
    return out
def F(u,y):
    (l1,p1,a1),(l2,p2,a2)=parts(u,y); m=np.maximum(l1.real,l2.real); f1,f2=np.exp(l1-m),np.exp(l2-m); w=u[:,:1]; f=(1-w)*f1+w*f2
    R1,R2=f1/f,f2/f
    return np.stack([(R1*p1).mean(1),(R1*a1).mean(1),(R2*p2).mean(1),(R2*a2).mean(1),(R2-R1).mean(1)],1)
def J(u,y):
    K=len(u); U=np.repeat(u[:,None,:],5,1).astype(complex); U[:,range(5),range(5)]+=1e-30j
    return np.moveaxis(F(U.reshape(-1,5),y).imag.reshape(K,5,5)/1e-30,1,2)   # d F_i / d u_j
def starts(y):
    b,c=1.,0.
    for _ in range(200):
        q=np.exp(b*(y-y.max())); s=(q*y).sum()/q.sum(); g=1/b+y.mean()-s; h=-1/b**2-((q*y*y).sum()/q.sum()-s*s); b=max(b-g/h,b/2)
    a=y.max()+np.log(np.exp(b*(y-y.max())).mean())/b
    P,A=np.meshgrid(np.linspace(np.log(.15),PMAX+.3,40),np.r_[np.linspace(y[0]-.6,y[-1]+.6,60),y]); K=P.size
    u=np.stack([np.zeros(K),np.full(K,np.log(b)),np.full(K,a),P.ravel(),A.ravel()],1)
    for _ in range(40):
        G=F(u,y)[:,2:4]; H=J(u,y)[:,2:4,3:5]
        with np.errstate(all="ignore"):
            det=H[:,0,0]*H[:,1,1]-H[:,0,1]*H[:,1,0]; d=np.stack([H[:,1,1]*G[:,0]-H[:,0,1]*G[:,1],-H[:,1,0]*G[:,0]+H[:,0,0]*G[:,1]],1)/det[:,None]
        d=np.nan_to_num(d); u[:,3:]-=d*np.minimum(1,.25/np.maximum(np.abs(d).max(1),1e-300))[:,None]
        u[:,3]=np.clip(u[:,3],-4,PMAX+2); u[:,4]=np.clip(u[:,4],y[0]-5,y[-1]+5)
    (l1,_,_),(l2,_,_)=parts(u,y); D=np.exp(l2-l1).mean(1); G=F(u,y)[:,2:4]
    ok=(np.abs(G).max(1)<1e-9*np.maximum(D,1e-3))&(D>1e-3)&(u[:,3]<PMAX+.3)&(np.abs(u[:,4]-u[:,2])+np.abs(u[:,3]-u[:,1])>1e-3)
    out=[]
    for v in u[ok]:
        if not any(np.max(np.abs(v-q))<1e-4 for q in out): out.append(v)
    return np.array(out).reshape(-1,5)
def follow(y,u0,steps=1500):
    u=u0.copy(); K=len(u); ds=np.full(K,.01); alive=np.ones(K,bool); t=None; hits=[]; ended=np.zeros(K,int); h=F(u,y)[:,4]
    _,_,V=np.linalg.svd(J(u,y)[:,:4]); t=V[:,4]; t*=np.sign(t[:,0]+1e-300)[:,None]
    for _ in range(steps):
        k=np.where(alive)[0]
        if not k.size: break
        v=u[k]+ds[k,None]*t[k]; good=np.ones(len(k),bool)
        for it in range(4):
            g=F(v,y)[:,:4]; Jv=J(v,y)[:,:4]; d=np.einsum('kij,kj->ki',np.linalg.pinv(Jv),g); v=v-d
        res=np.abs(F(v,y)[:,:4]).max(1); good=np.isfinite(res)&(res<1e-9)&(np.abs(v-u[k]).max(1)<3*ds[k])
        _,_,V=np.linalg.svd(np.nan_to_num(J(v,y)[:,:4])); s=V[:,4]; cs=(s*t[k]).sum(1); s*=np.sign(cs+1e-300)[:,None]; good&=np.abs(cs)>.95
        for j,i in enumerate(k):
            if not good[j]:
                ds[i]/=2
                if ds[i]<1e-8: alive[i]=False; ended[i]=3
                continue
            hn=F(v[j:j+1],y)[0,4]
            if hn*h[i]<0: hits.append((u[i]+(v[j]-u[i])*h[i]/(h[i]-hn)))
            u[i],t[i],h[i]=v[j],s[j],hn; ds[i]=min(ds[i]*1.5,.15)
            if not 0<v[j,0]<1: alive[i]=False; ended[i]=1 if v[j,0]>=1 else 2
            elif max(v[j,1],v[j,3])>PMAX+1.5: alive[i]=False; ended[i]=4
    follow.last=(u,t,ds)
    return hits,ended
def polish(hits,y):
    out=[]
    for v in hits:
        v=v[None].copy()
        for _ in range(30): v=v-np.linalg.lstsq(J(v,y)[0],F(v,y)[0],rcond=None)[0][None]
        if not np.all(np.isfinite(v)) or np.abs(F(v,y)).max()>1e-9 or not 0<v[0,0]<1: continue
        w=v[0,0]; H=J(v,y)[0]*np.array([1-w,1-w,w,w,1])[:,None]; H=H[[4,0,1,2,3]]   # slopes of the log-likelihood itself
        if np.linalg.eigvalsh((H+H.T)/2).max()<0: out.append(v[0])
    return out
def canon(w,p1,a1,p2,a2): return np.array([1-w,a1,a2,p1,p2] if a1<=a2 else [w,a2,a1,p2,p1])
if __name__=="__main__":
    np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); end=time.time()+float(sys.argv[2]); T=[0]*6; t_all=0
    while time.time()<end:
        n=int(rng.integers(13,61)); w=rng.uniform(.2,.8); A=[1,10**rng.uniform(.2,1.2)]; B=rng.uniform(.8,5,2)
        x=np.sort(np.where(rng.random(n)<w,A[0]*rng.weibull(B[0],n),A[1]*rng.weibull(B[1],n))); y=np.log(x)
        r=[np.stack([np.arange(n)<c,np.arange(n)>=c],1) for c in range(2,n-1,max(1,n//20))]
        for m in (2,3,4,6):
            for i in np.argsort(y[m-1:]-y[:n-m+1])[:5]: q=np.zeros(n); q[i:i+m]=1; r.append(np.stack([q,1-q],1))
        W,a,b,ll,tot,ok=em(x,np.stack(r).astype(float)*.998+.001,4000); known=[]
        for i in np.where(ok&(b.max(1)<15))[0]:
            c=canon(W[i,1],np.log(b[i,0]),np.log(a[i,0]),np.log(b[i,1]),np.log(a[i,1]))
            if not any(np.max(np.abs(c-q))<.05 for q in known): known.append(c)
        t=time.time(); S=starts(y); hits,ended=follow(y,S); got=[]
        for v in polish(hits,y):
            c=canon(*v)
            if max(v[1],v[3])<PMAX and not any(np.max(np.abs(c-q))<.05 for q in got): got.append(c)
        t_all+=time.time()-t; near=lambda c,Q:any(np.max(np.abs(c-q))<.05 for q in Q)
        T[0]+=1; T[1]+=len(known); T[2]+=sum(near(c,got) for c in known); T[3]+=len(got); T[4]+=sum(not near(c,known) for c in got); T[5]+=len(S)
    print("samples",T[0],"| peaks known from climbs",T[1],"of them on a curve",T[2],"| peaks on curves",T[3],"not known from climbs",T[4],"| curves a sample",round(T[5]/T[0],1),"time a sample",round(t_all/T[0],2))
