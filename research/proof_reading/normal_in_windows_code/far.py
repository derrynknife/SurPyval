"""Late entries more than 100 sigmas down are left out of the proof: how far
z there can move inside the circle, over random data with some of them."""
import numpy as np,surpyval as sp,warnings
from surpyval.univariate.parametric.fitters import one_peak as O
warnings.simplefilter("ignore"); r=np.random.default_rng(77); hi=-1e9; k=0; low=0; mm=0
keep=O._short_by; seen=[]
def spy(rows,t):
    b=float(t[0]); g=keep(rows,t); seen.append((rows,t,g[0])); return g
O._short_by=spy
for i in range(4000):
    m=int(r.integers(2,40)); a=float(r.choice([0,5,30,100,300])); x=np.sort(a+r.exponential(1/max(a,1),m)); c=(r.random(m)<.4)*1; c[0]=0
    n=r.integers(1,4,m)*int(r.choice([1,1000,10**6])); tl=np.where(r.random(m)<.7,x-r.exponential(1/max(a,1),m),-np.inf); far=r.random(m)<.4; 
    tl=np.where(far,-10.**r.uniform(1,4,m),tl); seen.clear()
    try: M=sp.Normal.fit(x,c=c,n=n,tl=tl)
    except Exception: continue
    if M.optimizer!="direct" or not seen: continue
    rows,t,gap=seen[-1]; mu,s=M.params; z=(tl-mu)/s; d=z[(z<=-100)&np.isfinite(z)]
    if not d.size or gap is None: continue
    k+=1; b=t[0]; ages=np.r_[rows.failed,rows.running,rows.start]; nn=np.r_[rows.n_failed,rows.n_running,rows.n_start]; q=b*ages+t[1]; h=O._hazard(q); f=np.arange(ages.size)<rows.failed.size; sg=np.where(np.arange(ages.size)<ages.size-rows.start.size,1,-1)
    v=np.column_stack([ages,np.ones(ages.size)]); H=v.T@((sg*nn*np.where(f,1,h*(h-q)))[:,None]*v); H[0,0]+=rows.n_failed.sum()/b**2
    S=np.linalg.inv(np.linalg.cholesky(H)).T; y=(d-t[1])/b; mv=np.linalg.norm(np.column_stack([y,np.ones(len(y))])@S,axis=1)
    rad=10*np.sqrt(2*1e-6)   # the most that the gap lets through
    hi=max(hi,float(np.max(d+mv*rad))); mm=max(mm,float(np.max(mv*rad/np.abs(d)))); low=max(low,abs(float(t[1])))
print(k,"highest z in the circle",hi,"largest move as a share",mm,"largest z at the centre",low)
