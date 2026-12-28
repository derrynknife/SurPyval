"""value, slopes and second slopes of log_gamma_ratio, hashed bit by bit: the same script on two heads"""
import hashlib,warnings,time,numpy as np,autograd.numpy as anp; from autograd import grad,hessian,elementwise_grad as eg,jacobian; warnings.simplefilter("ignore")
from surpyval.utils import autograd_gamma_compat as ag; f=ag.log_gamma_ratio; r=np.random.default_rng(281228); H={}; bad=0
L=[]
def put(k,v): L.append((j,k,np.asarray(v,float),p,q)); H.setdefault(k,hashlib.sha256()).update((np.asarray(v,float)+0.0).tobytes())
np.seterr(all="ignore")
for j in range(1500):
    n=int(r.integers(0,9)); lo=float(r.choice([1e-3,5,9.9999999,10,50])); y=lo+np.exp(r.normal(0,4,n))*float(r.choice([0,1e-15,1,1e6])); a=float(np.exp(r.normal(0,5))); A=np.exp(r.normal(0,5,n)); 
    if j%7==0 and n: y[r.integers(n)]=r.choice([10.,np.nextafter(10,0),np.inf,np.nan,1e300])
    for k,(p,q) in dict(s=(y,a),v=(y,A),b=(y[:,None],A[None,:] if n else np.ones((1,2))),o=(float(y[0]) if n else 11.,A)).items():
        put(k+"0",f(p,q))
        t=lambda v:anp.sum(f(p+v[0],q*v[1]))
        put(k+"1",grad(t)(np.array([0.,1.])))
        if j%4==0: put(k+"2",hessian(t)(np.array([0.,1.])))
        if np.size(p): put(k+"e",eg(f,0)(np.asarray(p,float)*np.ones(np.shape(q)) if k!="b" else p,q))
print({k:v.hexdigest()[:12] for k,v in H.items()})

import pickle,sys; pickle.dump(L,open(sys.argv[1],'wb'))
