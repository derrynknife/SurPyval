# Each bound by itself, seed 11: (a) the ceiling of a triangle (Theorem 7) against members in it, at any share;
# (b) the ceiling of a fit (Theorem 6), asked at a point off the best, against the best.
import time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import share_proof as S
warnings.simplefilter('ignore');np.seterr(all='ignore')
rng=np.random.default_rng(11);C=collections.Counter();least=np.inf
F=['Weibull','LogNormal','LogLogistic','Normal','Logistic','Gumbel','GumbelLEV']
t0=time.time();i=0
while time.time()-t0<25:
    i+=1;f=F[i%7]
    k,r=rng.integers(1,6),rng.integers(1,5)
    x=[];c=[];n=[]
    for _ in range(k):
        a=rng.uniform(1,9);q=rng.integers(0,3)
        x.append([a,a] if q<2 else [a,a+rng.uniform(.1,3)]);c.append([0,-1,2][q]);n.append(int(rng.integers(1,40)))
    for _ in range(r):
        a=rng.uniform(1,12);x.append([a,a]);c.append(1);n.append(int(rng.integers(1,200)))
    data=sp.SurpyvalData(np.array(x),c=c,n=n)
    place=S._place(f+'_',data)
    if place is None:continue
    rows=S._rows_of(f+'_',data,place,False)
    T=np.empty((60,3,2));m=np.c_[rng.normal(0,2,60),np.exp(rng.normal(0,1,60))];sz=np.exp(rng.uniform(-7,0,60))
    for j in range(3):T[:,j]=m+sz[:,None]*rng.normal(0,1,(60,2))
    T[:,:,1]=np.maximum(T[:,:,1],0)
    G=rows.log_cdf(T.reshape(-1,2)).reshape(60,3,-1)
    top=S._ceilings(rows,T,G).highest
    for _ in range(12):
        w=rng.dirichlet([.4]*3,60);t=np.einsum('ki,kij->kj',w,T);ok=t[:,1]>0
        for phi in (np.log(rng.uniform(0,1,60)),rows.best_share(rows.log_cdf(t),rows.failed)):
            v=rows.value(t,phi);good=ok&np.isfinite(v)&np.isfinite(top)
            gap=(top-v)[good]
            C['triangle members']+=int(good.sum());C['above the ceiling']+=int((gap<-1e-9*np.maximum(1,np.abs(v[good]))).sum())
            if gap.size:least=min(least,gap.min())
        C['finite ceilings']+=int(np.isfinite(top).sum())
print(dict(C),'least room',least)
C=collections.Counter();rat=[];t0=time.time();E=['Normal','LogNormal','Gamma','Beta','InverseGaussian','Exponential','Rayleigh'];i=0
while time.time()-t0<25:
    i+=1;f=E[i%7];D=getattr(sp,f)
    k,r=int(rng.integers(2,7)),int(rng.integers(1,4))
    x=np.r_[rng.uniform(.05,.8,k),rng.uniform(.05,.95,r)];c=np.r_[np.zeros(k),np.ones(r)].astype(int);n=rng.integers(1,60,k+r)
    try:m=D.fit(x,c=c,n=n,lfp=True)
    except Exception:C[f,'refused']+=1;continue
    if m.maximum!='verified':C[f,'other']+=1;continue
    data=m.surv_data;q=np.array(m.params,float);p=float(m.lfp_p)
    def ll(q,p):return float(np.sum(data.n_o*(np.log(p)+D.log_df(data.x_o,*q)))+np.sum(data.n_r*np.log1p(-p*np.exp(D.log_ff(data.x_r,*q)))))
    best=ll(q,p)
    for e in (1e-5,1e-4,1e-3):
        q2=q*(1+e*.05*rng.normal(size=q.size));p2=min(p*(1+e*rng.normal()),1.)
        s=S._by_tangent(D,data,q2,p2,{},None)
        if s is None:C['no proof off the best']+=1;continue
        true=best-ll(q2,p2);C['asked']+=1
        if true>s+1e-11*max(1,abs(best)):C['TOO LOW']+=1;print(f,e,true,s)
        if true>1e-9:rat.append(s/true)
print({str(k):v for k,v in C.items()},'least ratio of ceiling to truth',min(rat,default=None),len(rat))
