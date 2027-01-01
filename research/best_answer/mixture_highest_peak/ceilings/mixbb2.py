# Is a peak of a mix of two Weibulls the highest, with limits on shape and share? Lindsay's gradient function as the bound.
# log density of a part: log b + z - e^z - y, z = b y - c, concave in (b, c). Floating point: a trial, no proof.
import sys,time,numpy as np; sys.path.insert(0,".")
from mixrule import em
BMAX,BMIN,WMIN,EPS=15.,.2,.05,.1
def best_by_climbs(x):
    n=len(x); cuts=np.stack([np.stack([np.arange(n)<c,np.arange(n)>=c],1) for c in range(2,n-1)]).astype(float)*.998+.001
    runs=[]
    for m in (2,3,4,6):
        for i in np.argsort(np.log(x[m-1:]/x[:n-m+1]))[:5]: u=np.zeros(n); u[i:i+m]=1; runs.append(np.stack([u,1-u],1))
    w,a,b,ll,t,ok=em(x,np.r_[cuts,np.stack(runs)*.998+.001],4000)
    ok&=(b.max(1)<=BMAX)&(b.min(1)>=BMIN)&(w.min(1)>=WMIN)
    return (ll[ok].max(),np.where(ok)[0][np.argmax(ll[ok])],w,a,b) if ok.any() else None
def prove(x,V,limit=30.,cells0=8):
    n=len(x); y=np.log(x)-np.log(x).mean(); base=-np.log(x).sum(); R=max(-y[0],y[-1])+1.0   # the place of a part: within the data or e-fold off
    eb=np.geomspace(BMIN,BMAX,cells0+1); C=[]
    for i in range(cells0):
        top=eb[i+1]*R; k=6
        for j in range(k): C.append([eb[i],eb[i+1],-top+2*top*j/k,-top+2*top*(j+1)/k])
    C=np.array(C); i,j=np.triu_indices(len(C)); P=np.c_[C[i],C[j]]; done=0; t0=time.time(); worst=-np.inf
    while len(P):
        if time.time()-t0>limit: return None,done,time.time()-t0,len(P)
        Q,P=P[-4000:],P[:-4000]; done+=len(Q)
        mid=[]; grad=[]
        for s in (0,4):
            b=.5*(Q[:,s]+Q[:,s+1])[:,None]; c=.5*(Q[:,s+2]+Q[:,s+3])[:,None]; z=b*y-c; e=np.exp(np.minimum(z,300))
            mid.append(np.log(b)+z-e); grad.append((1/b+y*(1-e),-(1-e),.5*(Q[:,s+1]-Q[:,s])[:,None],.5*(Q[:,s+3]-Q[:,s+2])[:,None]))
        at=[]
        for k in (0,1):
            g1,g2,h1,h2=grad[k]
            at+=[mid[k]+a_*g1*h1+b_*g2*h2 for a_ in (1,-1) for b_ in (1,-1)]
        at=np.stack(at,1); m=at.max(1); p=np.exp(at-m[:,None,:]); w=np.full((len(Q),8,1),1/8)
        for _ in range(25):
            f=(w*p).sum(1); w=w*(p/f[:,None,:]).mean(2,keepdims=True)
        f=(w*p).sum(1); hi_=(p/f[:,None,:]).mean(2).max(1); f=np.log(f)+m; size=[]
        for k in (0,1):
            g1,g2,h1,h2=grad[k]; r=(w[:,4*k:4*k+4]*np.exp(at[:,4*k:4*k+4]-f[:,None,:])).sum(1)
            size+=[(r*np.minimum(np.abs(g1*h1),50)).sum(1)+1e-6*h1[:,0],(r*np.minimum(np.abs(g2*h2),50)).sum(1)+1e-6*h2[:,0]]
        U=base+f.sum(1)+n*np.log(hi_); keep=U>V+EPS
        if not keep.any(): continue
        S=Q[keep]; which=np.argmax(np.stack(size,1)[keep],1); r=np.arange(len(S)); lo_i=np.array([0,2,4,6])[which]; A,B=S.copy(),S.copy(); mm=.5*(S[r,lo_i]+S[r,lo_i+1]); A[r,lo_i+1]=mm; B[r,lo_i]=mm
        N=np.r_[A,B]
        # parts whose place is out of reach
        for s in (0,4):
            ok=(N[:,s+2]<=N[:,s+1]*R)&(N[:,s+3]>=-N[:,s+1]*R); N=N[ok]
        P=np.r_[P,N]
        if len(P)>3_000_000: return None,done,time.time()-t0,len(P)
    return True,done,time.time()-t0,0
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[1]))
    for n in map(int,sys.argv[2].split(",")):
        w=rng.uniform(.25,.75); A=[1,10**rng.uniform(.3,1.2)]; B=rng.uniform(.9,4,2)
        x=np.sort(np.where(rng.random(n)<w,A[0]*rng.weibull(B[0],n),A[1]*rng.weibull(B[1],n)))
        t=time.time(); got=best_by_climbs(x); t=time.time()-t
        if got is None: print(n,"no sensible peak"); continue
        V,i,w_,a_,b_=got; r=prove(x,V,float(sys.argv[3]))
        print(n,"climbs",round(t,2),"s height",round(V,3),"shapes",b_[i].round(1),"share",w_[i].round(2),"| none higher by 0.1:",r[0],"pairs",r[1],"time",round(r[2],1),"left",r[3],flush=True)
