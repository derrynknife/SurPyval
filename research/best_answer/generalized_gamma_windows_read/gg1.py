# GeneralizedGamma in windows: label, value, time; seeds first
import sys,time,pickle,warnings,signal,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__,flush=True)
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
def data(s):
    r=np.random.default_rng([150,s]); n=int(r.choice([5,8,12,20,40,100],p=[.15,.25,.25,.2,.1,.05])); kind=int(r.integers(5)); m=n*30
    law=[lambda k:np.exp(r.normal(2,.6,k)),lambda k:10*r.weibull(r.choice([.8,1.5,4]),k),lambda k:np.exp(r.uniform(1,3.4,k)),lambda k:r.gamma(3,3,k),lambda k:30*r.random(k)**(1/r.uniform(.5,4))][kind]; y=law(m)
    w=int(r.integers(6)); lo,hi=np.quantile(y,[r.uniform(.05,.5),r.uniform(.5,.95)])
    tl=np.full(m,-np.inf); tr=np.full(m,np.inf)
    if w in(0,2): tr[:]=hi
    if w in(1,2): tl[:]=lo
    if w==3: tl=np.where(r.random(m)<.7,lo*r.random(m),-np.inf); 
    if w==4: tr=np.where(r.random(m)<.7,hi*r.uniform(1,3,m),np.inf); tl=np.where(r.random(m)<.4,lo*r.random(m),-np.inf)
    if w==5: tl=lo*r.uniform(.2,1,m); tr=hi*r.uniform(1,2,m)
    ok=(y>tl)&(y<tr); y,tl,tr=y[ok][:n],tl[ok][:n],tr[ok][:n]; n=len(y); y=np.round(y,2)+.001; c=r.choice([0,1,-1,2],n,p=[[1,0,0,0],[.7,.3,0,0],[.6,.2,.1,.1]][int(r.integers(3))]); c[:2]=0
    x=np.c_[y,y].astype(float); g=c==2; x[g,1]=np.where(np.isfinite(tr[g]),np.minimum(y[g]*1.4,y[g]+.9*(tr[g]-y[g])),y[g]*1.4)
    z=c==1; x[z]=np.where(np.isfinite(tl[z]),np.maximum(tl[z]*1.01,y[z]*.8),y[z]*.8)[:,None] if z.any() else x[z]
    kw=dict(c=c,t=np.c_[tl,tr]); 
    if r.random()<.2: kw["n"]=r.integers(1,4,n)
    return x,kw,w
def fit(s,u=1.):
    x,kw,w=data(s); kw=dict(kw,t=kw["t"]*u); xx=x*u if (kw["c"]==2).any() else x[:,0]*u; t=time.time(); signal.alarm(120)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=sp.GeneralizedGamma.fit(xx,**kw); o=(m.maximum,np.array(m.params),-float(m.neg_ll()))
        except Late: o=("cut",None,np.nan)
        except Exception as e: o=(type(e).__name__,None,np.nan)
        finally: signal.alarm(0)
    return o,time.time()-t,[str(i.message)[:600] for i in W]
if __name__=="__main__":
    O={}; end=time.time()+float(sys.argv[2])
    for s in range(int(sys.argv[3]),10**6,int(sys.argv[4])):
        if time.time()>end: break
        O[s]=fit(s); pickle.dump(O,open(sys.argv[1],"wb"))
    print(len(O))
