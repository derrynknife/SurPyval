import sys,time,resource,warnings,numpy as np;from surpyval.degradation import GammaProcess,WienerProcess
warnings.simplefilter("ignore");F={"G":GammaProcess,"W":WienerProcess}[sys.argv[1]];n=int(sys.argv[2]);r=np.random.default_rng(1)
resource.setrlimit(resource.RLIMIT_AS,(6*2**30,6*2**30))
x=np.arange(n+1.);Z=r.normal(60,8,n+1);dy=r.gamma(2*np.exp(.03*(Z[1:]-60)))/2;y=np.r_[0,np.cumsum(dy)];t=time.time()
try:m=F.fit(x,y,np.ones(n+1),threshold=1e9,Z=Z);o=(m.maximum,np.round(m.gamma,5))
except BaseException as e:o=type(e).__name__+" "+str(e)[:120]
print(sys.argv[1:],o,round(time.time()-t,1),"s",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MB")
