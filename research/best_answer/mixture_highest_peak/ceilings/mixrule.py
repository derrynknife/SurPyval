# Rules for choosing among the peaks of a mix of two Weibulls, failures only, truth known.
import sys, time, numpy as np
def logf(x,w,a,b):  # x (n,), params (s,2) -> (s,n,2)
    z=np.log(x)[None,:,None]-np.log(a)[:,None,:]
    return np.log(w)[:,None,:]+np.log(b)[:,None,:]-np.log(x)[None,:,None]+b[:,None,:]*z-np.exp(np.minimum(b[:,None,:]*z,600))
def em(x,r,it=1500):
    lx=np.log(x); s=r.shape[0]; b=np.ones((s,2)); alive=np.ones(s,bool); old=np.full(s,-np.inf)
    cap=3.7/np.min(np.diff(np.sort(lx)))
    for k in range(it):
        N=r.sum(1); w=N/len(x)
        for _ in range(8 if k<5 else 3):   # Newton for the shape of each weighted part
            p=np.exp(b[:,None,:]*(lx-lx.max())[None,:,None])*r
            A=p.sum(1); B=(p*lx[None,:,None]).sum(1); C=(p*lx[None,:,None]**2).sum(1); m=(r*lx[None,:,None]).sum(1)/N
            g=1/b+m-B/A; h=-1/b**2-(C/A-(B/A)**2); new=b-g/h
            b=np.where(new>0,np.minimum(new,5*b),b/2)
        p=np.exp(b[:,None,:]*(lx-lx.max())[None,:,None])*r
        a=np.exp(lx.max())*(p.sum(1)/N)**(1/b)
        L=logf(x,w,a,b); m=L.max(2); tot=m+np.log(np.exp(L-m[...,None]).sum(2)); ll=tot.sum(1)
        r=np.exp(L-tot[...,None]); r=np.maximum(r,1e-300)
        if np.all((np.abs(ll-old)<1e-9)|~np.isfinite(ll)|(b.max(1)>cap)): break
        old=ll
    ok=np.isfinite(ll)&(b.max(1)<cap)&(w.min(1)>1e-3)
    return w,a,b,ll,tot,ok
def sf(t,w,a,b): return (w*np.exp(-(t[:,None]/a)**b)).sum(1)
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[1])); end=time.time()+float(sys.argv[2])
    rules=["now","highest","3-deleted","ratio<10","ratio<10 then highest 3-del"]; D=[]; n_s=0; better=0; closer={k:[0,0] for k in rules[1:]}
    while time.time()<end:
        n=int(rng.integers(30,101)); w=rng.uniform(.2,.8); W=np.array([w,1-w]); A=np.array([1,10**rng.uniform(.2,1.2)]); B=rng.uniform(.8,5,2)
        k=rng.random(n)<w; x=np.sort(np.where(k,A[0]*rng.weibull(B[0],n),A[1]*rng.weibull(B[1],n)))
        cuts=np.unique(np.r_[n//2,np.linspace(3,n-3,13).astype(int)]); 
        r=np.stack([np.stack([np.arange(n)<c,np.arange(n)>=c],1) for c in cuts]).astype(float)*(1-2e-3)+1e-3
        w_,a_,b_,ll,tot,ok=em(x,r)
        i0=int(np.where(cuts==n//2)[0][0])
        if not ok[i0] or not ok.any(): continue
        n_s+=1; idx=np.where(ok)[0]
        kd=np.sort(tot,axis=1)[:,:-3].sum(1); ratio=b_.max(1)/b_.min(1)
        pick=lambda s,c: c[np.argmax(s[c])]
        mild=idx[ratio[idx]<10]; mild=mild if mild.size else idx
        ch=[i0,pick(ll,idx),pick(kd,idx),pick(ll,mild),pick(kd,mild)]
        t=np.quantile(np.r_[A[0]*rng.weibull(B[0],int(4000*w)),A[1]*rng.weibull(B[1],int(4000*(1-w)))],np.linspace(.005,.995,200)); S=sf(t,W,A,B)
        d=[np.mean(np.abs(sf(t,w_[i],a_[i],b_[i])-S)) for i in ch]
        if ll[ch[1]]-ll[i0]>1:
            better+=1
            D.append(d)
            for q,i,e in zip(rules[1:],ch[1:],d[1:]):
                if abs(ll[i]-ll[i0])>1e-3: closer[q][0]+=1; closer[q][1]+=e<d[0]
    D=np.array(D); print("samples",n_s,"with a peak higher by more than 1:",better)
    for j,q in enumerate(rules): print(f"{q:30s} mean distance {D[:,j].mean():.4f}", "" if j==0 else f"moved on {closer[q][0]}, nearer the truth on {closer[q][1]}")
