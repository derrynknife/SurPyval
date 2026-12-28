# one sample, windows and ranges with far (or tiny) ends: does the end's size change what is said? label, existence, refusal, estimate. seeds first
import warnings; warnings.simplefilter("ignore")
import sys,pickle,time,numpy as np,surpyval as sp
F=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic","Exponential","Rayleigh","Gompertz","Gamma","InverseGaussian","BirnbaumSaunders","ExpoWeibull")
ENDS=(1e3,1e12,1e14,1e15,1e18,np.inf); LOW=(None,0.,1e-300)
def data(s):
    r=np.random.default_rng([118,s]); n=int(r.integers(2,7)); x=np.round(r.uniform(1,9,n),1); k=s%8
    # kinds: 0 failures in windows; 1 all failures at one age; 2 ages apart by a last place; 3 ranges meeting at one age; 4 ranges apart by rounding; 5 ranges really apart by 1e-6; 6 late entry too; 7 running units
    c=np.zeros(n,int); xl=x.copy(); xr=x.copy(); tl=np.zeros(n)
    if k in(1,2): xl[:]=xr[:]=x[0]
    if k==2: xl[0]=xr[0]=np.nextafter(x[0],99) if s%16<8 else x[0]*(1+4e-16)
    if k in(3,4,5): a=x[0]; g={3:0,4:2e-16*a,5:1e-6*a}[k]; m=np.arange(n)%2==0; xl=np.where(m,a+g,np.maximum(a-r.uniform(.5,1,n),.1)); xr=np.where(m,np.inf,a); c[:]=2
    if k in(6,2): tl=np.round(xl*r.uniform(.1,.8,n),2)
    if k==7: c[r.random(n)<.4]=1
    return n,xl,xr,c,tl,k,r.random(n)<r.choice([.5,1.])
O={}; end=time.time()+float(sys.argv[4])
for s in range(int(sys.argv[2]),10**6,int(sys.argv[3])):
    if time.time()>end: break
    n,xl,xr,c,tl,k,win=data(s); U=(1.,3.6e12,1e-9)[(s//8)%3]
    for nm in (F[(s//8)%14],F[(s//8+5)%14]):
        for E in ENDS:
            if k in(3,4,5): R=np.where(np.isinf(xr),E,xr); T=np.where(win,E,np.inf) if s%2 else np.full(n,np.inf)
            else: R=xr; T=np.where(win,E,np.inf)
            t=np.c_[np.where(tl>0,tl*U,(-np.inf,0.,1e-300)[s%3]),T*U]
            X=np.c_[xl*U,R*U] if k in(3,4,5) else xl*U
            q=time.time()
            try: m=getattr(sp,nm).fit(X,c=np.where(np.isinf(R),1,c) if k in(3,4,5) and False else c,t=t); v=(m.maximum,m.maximum_exists,(np.asarray(m.params)).tolist(),float(m.neg_ll()))
            except Exception as e: v=(type(e).__name__,str(e)[:160],None,None)
            O[s,nm,E]=v+(time.time()-q,k,U)
    pickle.dump(O,open(sys.argv[1],"wb"))
