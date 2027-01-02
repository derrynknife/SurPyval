import ctypes,sys,time,numpy as np; np.seterr(all="ignore")
from mixcert import sample; from mixcert_run5 import known
L=ctypes.CDLL("./oldbb/bb.so"); L.bb.restype=ctypes.c_long; D=ctypes.POINTER(ctypes.c_double); ptr=lambda v:v.ctypes.data_as(D)
rng=np.random.default_rng(int(sys.argv[1])); ns=[15,25,40,60,100]; end=time.time()+float(sys.argv[2]); j=0
while time.time()<end:
    n=ns[j%5]; j+=1; x=sample(rng,n); K=known(x)
    if not K: continue
    y=np.log(x); dom=np.array([y[0],y[-1],.2,15.]); out=np.zeros(4); t=time.time()
    s=L.bb(ptr(y),n,ctypes.c_double(K[0][1]+y.sum()),ctypes.c_double(.1),ptr(dom),ctypes.c_long(int(2.5e8/n/4)),ptr(out)); print(n,"old program, none higher by 0.1:",s>0,"boxes",abs(s),"time",round(time.time()-t,1),flush=True)
