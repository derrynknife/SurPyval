import warnings,sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.integrate import quad
# one unit each: failed from b in (0, 1], a running; the chance is int f_b S_a. Set the parameters
def true(X,e,c,m):
    (a1,b1),(a2,b2)=[m.models[k].params for k in "ab"]; H=[lambda y:np.exp(b1*(y-np.log(a1))),lambda y:np.exp(b2*(y-np.log(a2)))]; B=(b1,b2); A=(np.log(a1),np.log(a2)); t=0
    for (l,h),k,q in zip(X,e,c):
        if q==1: t+=H[0](np.log(l))+H[1](np.log(l)); continue
        i="ab".index(k); g=lambda y:B[i]*H[i](y)*np.exp(-H[0](y)-H[1](y))
        if q==0: t-=np.log(g(np.log(l)))-np.log(l); continue
        lo=np.log(l) if l>0 else A[i]-45/B[i]; cut=np.unique(np.clip(np.concatenate([[lo,np.log(h)]]+[A[j]+np.arange(-45,5,.5)/B[j] for j in (0,1)]),lo,np.log(h)))
        t-=np.log(sum(quad(g,u,v,epsabs=0,epsrel=1e-11)[0] for u,v in zip(cut,cut[1:])))
    return t
def fit(X,e,c):
    return sp.ParametricCompetingRisks.fit(X,e,c=c,dist=sp.Weibull)
if __name__=="__main__":
    print(sp.__file__)
    r0=0; wst=[]
    import signal
    def al(*a): raise TimeoutError
    signal.signal(signal.SIGALRM,al)
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        r=np.random.default_rng(51000+s); m=int(r.integers(8,40)); T=np.c_[r.weibull(r.choice([.15,.3,.5]),m)*r.choice([1.,10,100]),r.weibull(r.choice([.8,1.5,3]),m)*r.choice([1.,3.,10.])]
        t=T.min(1); e=np.array(["a","b"],object)[T.argmin(1)]; X=np.c_[np.floor(t),np.floor(t)+1]; c=np.full(m,2); z=X[:,0]>=6; X[z]=6; c[z]=1; e[z]=None
        if (e=="a").sum()<2 or (e=="b").sum()<2: continue
        signal.alarm(40)
        try: M=fit(X,e,c); d=M.neg_ll()-true(X,e,c,M)
        except Exception as q: signal.alarm(0); continue
        signal.alarm(0); r0+=1; wst.append((float(abs(d)),s,m,M.maximum if hasattr(M,"maximum") else "",[M.models[k].params.round(4).tolist() for k in "ab"]))
    wst.sort(key=lambda u:-u[0]); print("fits",r0); [print(w) for w in wst if w[0]>1e-7 and min(q[1] for q in w[4])>.004]
