import ctypes,time,sys,numpy as np
from scipy.optimize import minimize
import surpyval as sp
L=ctypes.CDLL("./bb.so"); L.bb.restype=ctypes.c_long
D=ctypes.POINTER(ctypes.c_double); ptr=lambda v:v.ctypes.data_as(D)
r=np.random.default_rng(2)
x=np.round(np.concatenate([sp.Weibull.qf(r.random(40),30,3.),sp.Weibull.qf(r.random(40),100,5.)]),2)
def nll(p,y):
    w=1/(1+np.exp(-p[0])); a=p[[1,3]]; b=np.exp(p[[2,4]]); z=b[:,None]*(y-a[:,None])
    with np.errstate(all="ignore"): q=b[:,None]*np.exp(z-np.exp(z)); return -np.log(w*q[0]+(1-w)*q[1]+1e-300).sum()
def best(y,rng,k=40,top=200.):
    out=[]
    for _ in range(k):
        s=np.r_[rng.normal(),rng.choice(y),rng.uniform(-.5,3),rng.choice(y),rng.uniform(-.5,3)]
        o=minimize(nll,s,args=(y,),method="BFGS")
        if np.exp(max(o.x[2],o.x[4]))<top and abs(o.x[0])<12: out.append((-o.fun,tuple(np.round(o.x,4))))
    return sorted(out,reverse=True)
n=sys.argv[1]; X=x if n=="80" else np.r_[x[:10],x[40:50]]; y=np.sort(np.log(X)); 
B=best(y,np.random.default_rng(0)); f=B[0]; print("units",len(y),"fit",f[0]-y.sum(),"w a logb",f[1],"others",sorted({round(v-y.sum(),2) for v,_ in B},reverse=True)[:6])
for hi,eps in ((float(sys.argv[2]),float(sys.argv[3])),):
    dom=np.array([y[0]-20,y[-1]+20,1e-9,hi]); out=np.zeros(4); t=time.time()
    s=L.bb(ptr(y),len(y),ctypes.c_double(f[0]),ctypes.c_double(eps),ptr(dom),ctypes.c_long(int(float(sys.argv[4]))),ptr(out))
    print("shapes up to",hi,"eps",eps,"boxes",s,"PROVEN" if s>0 else "stopped, left %d"%out[0],"%.1f s"%(time.time()-t),"excluded crudely",out[2])
