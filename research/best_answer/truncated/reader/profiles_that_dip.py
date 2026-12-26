# looks for data with two peaks of a Normal likelihood with windows. usage: class seed
import sys,time,warnings,numpy as np
warnings.simplefilter('ignore');np.seterr(all='ignore')
from scipy.special import log_ndtr
cls,seed=sys.argv[1],int(sys.argv[2]);rng=np.random.default_rng(seed)
def ldiff(a,b): # log(Phi(b)-Phi(a)), a<b
    fl=a+b>0; lo=np.where(fl,-b,a);hi=np.where(fl,-a,b)
    A=log_ndtr(hi);B=log_ndtr(lo)
    with np.errstate(all='ignore'): return A+np.log(-np.expm1(np.minimum(B-A,-1e-300)))
def LL(rows,mu,ls):
    s=np.exp(ls);t=0
    for k,l,r,tl,tr,n in rows:
        z=lambda x:(x-mu)/s if np.isfinite(x) else np.full_like(s,x)
        num=-.5*z(l)**2-ls if k=='x' else ldiff(z(l),z(r))
        t=t+n*(num-(ldiff(z(tl),z(tr)) if np.isfinite(tl) or np.isfinite(tr) else 0))
    return t
def make():
    rows=[];I=np.inf
    for _ in range(rng.integers(2,6)):
        n=float(np.exp(rng.uniform(0,4)).round());p=np.sort(rng.uniform(0,10,4));k=rng.random()<.4
        if cls=='run_right': rows.append(('x',p[1],0,-I,p[2] if rng.random()<.7 else I,n) if k else ('r',p[1],p[2],-I,p[2],n) if rng.random()<.7 else ('r',p[1],I,-I,I,n))
        if cls=='found_left': rows.append(('x',p[1],0,p[0] if rng.random()<.7 else -I,I,n) if k else ('r',p[0],p[1],p[0],I,n) if rng.random()<.7 else ('r',-I,p[1],-I,I,n))
        if cls=='interval_left': rows.append(('x',p[1],0,p[0],I,n) if k else ('r',p[1],p[2],p[0] if rng.random()<.7 else -I,I,n))
        if cls=='run_both': rows.append(('x',p[1],0,p[0],p[3],n) if k else ('r',p[1],p[3],p[0],p[3],n))
        if cls=='late_run': rows.append(('x',p[1],0,p[0] if rng.random()<.7 else -I,I,n) if k else ('r',p[1],I,p[0] if rng.random()<.7 else -I,I,n))
    return rows

LS=np.linspace(-2.5,6,44)
def profile(rows,LS):
    s=np.exp(LS)[:,None]
    m=np.concatenate([np.broadcast_to(np.linspace(-1,11,61),(len(LS),61)),5+s*np.sinh(np.linspace(-4.5,4.5,46))[None]],1);m=np.sort(m,1)
    for it in range(5):
        v=LL(rows,m,np.broadcast_to(LS[:,None],m.shape));v=np.where(np.isfinite(v),v,-1e300)
        j=np.argmax(v,1);k=np.arange(len(LS));best=v[k,j]
        lo=m[k,np.maximum(j-1,0)];hi=m[k,np.minimum(j+1,m.shape[1]-1)]
        m=lo[:,None]+(hi-lo)[:,None]*np.linspace(0,1,13)
    return best,(lo+hi)/2
t0=time.time();N=f=0;top=[]
while time.time()-t0<40:
    rows=make()
    if not any(r[0]=='x' for r in rows):continue
    N+=1;p,_=profile(rows,LS)
    left=np.maximum.accumulate(p);right=np.maximum.accumulate(p[::-1])[::-1]
    dip=np.minimum(left,right)-p
    d=dip.max()
    if d>1e-5:
        f+=1;top.append((d/sum(r[-1] for r in rows),d,int(np.argmax(dip)),rows,p))
top.sort(key=lambda q:-q[1])
print(cls,seed,'datasets',N,'whose profile dips',f)
for q in top[:3]:
    print(' dip',round(q[1],5),'at',round(LS[q[2]],2),[(r[0],)+tuple(round(float(v),2) for v in r[1:]) for r in q[3]]);print('   ',q[4].round(4).tolist())
