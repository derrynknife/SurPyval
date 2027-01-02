import ctypes,sys,time,numpy as np,warnings; warnings.simplefilter("ignore")
import breakA as K
from scipy.optimize import minimize
L=ctypes.CDLL("./hp.so"); L.hp.restype=ctypes.c_long; D=ctypes.POINTER(ctypes.c_double); ptr=lambda v:v.ctypes.data_as(D)
def peaks(y,k=60,seed=0):
    R=np.random.default_rng(seed); n=np.ones(len(y)); run=np.zeros(len(y),bool); out={}
    for _ in range(k):
        o=minimize(K.fg,np.r_[R.normal(),R.choice(y),R.uniform(-.5,3),R.choice(y),R.uniform(-.5,3)],args=(y,n,run),jac=True,method="BFGS"); q=o.x
        if np.all(np.isfinite(q)) and np.exp(max(q[2],q[4]))*np.min(np.diff(y))<50:
            v=K.polish(q,y,n,run)
            if v: out[round(-v[0],5)]=v[1]
    return sorted(out.items(),reverse=True)
def prove(y,top,maxn):
    d=np.array([np.log(2.0872/np.ptp(y)),np.log(3.7/np.min(np.diff(y)))]); o=np.zeros(12); t=time.time(); s=L.hp(ptr(y),len(y),ctypes.c_double(top),ptr(d),ctypes.c_long(int(maxn)),ptr(o)); return s,round(time.time()-t,1),o,d
def sets():
    r=np.random.default_rng(7); W=lambda k,a,b:a*(-np.log(r.random(k)))**(1/b)
    return {"10":np.r_[W(5,30,3.),W(5,100,5.)],"6":np.r_[W(3,30,3.),W(3,100,5.)],"20":np.r_[W(10,30,3.),W(10,100,5.)],"40 one":W(40,50,2.),"40 early":np.r_[W(8,20,.8),W(32,100,4.)],"50 close":np.r_[W(25,30,2.),W(25,60,3.)],"80":np.r_[W(40,30,3.),W(40,100,5.)]}
if __name__=="__main__":
    S=sets()
    for nm in sys.argv[3:]:
        y=np.unique(np.log(np.round(S[nm],2))); P=peaks(y); v=P[0][0]; s,t,o,d=prove(y,v+float(sys.argv[1]),float(sys.argv[2])); print(nm,"N",len(y),"peaks",[round(p,3) for p,_ in P[:4]],"shapes",np.round(np.exp(P[0][1][[2,4]]),1),"b to",round(np.exp(d[1]),1),"DONE" if s>0 else "NOT","boxes",abs(s),t,"s; left, limit, height, slope, curve:",o[:5].astype(int),"" if s>0 else np.round(o[5:10],3),flush=True)
