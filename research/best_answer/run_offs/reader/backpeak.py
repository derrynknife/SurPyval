"""The moved answers in my own likelihood (one line z = b*y - a - Z.g, y the log age, or the age for Gumbel and Logistic):
slope, bend, a longer climb from it, and the best of 60 climbs."""
import sys,json,numpy as np; from scipy.optimize import minimize; from scipy.special import log_expit
sys.path.insert(0,"../wt"); from back import data; import importlib.util; np.seterr(all="ignore")
spec=importlib.util.spec_from_file_location("cmpx","../wt/backcmp.py")
S="../wt"
def L(w):
    o={}
    for i in("_0","_1"):
        for l in open(f"{S}/bk_{w}{i}"):
            try: x=json.loads(l); o[x[0],x[1]]=x
            except Exception: pass
    return o
a,b=L("sw2"),L("sw")
def model(k,name):
    lg="Gum" not in name and "Logis" not in name; law="sev" if name[0]=="W" or "Gum" in name or "Exp" in name else "log"
    X=np.asarray(k["x"],float); X=X if X.ndim==2 else np.c_[X,X]; n=k["n"]; c=k["c"]; Z=k["Z"]; m=len(n); tl=k.get("tl",np.full(m,0. if lg else -np.inf)); tr=k.get("tr",np.full(m,np.inf)); f=np.log if lg else (lambda v:v)
    if not lg and "tl" in k: pass
    lo=np.where(c==-1,tl,X[:,0]); hi=np.where(c==1,tr,X[:,1]); Y=[f(v) for v in(lo,hi,tl,tr)]
    def lS(z): return -np.exp(z) if law=="sev" else log_expit(-z)
    def gap(p,q):   # log(F(q)-F(p))
        if law=="sev": A=-np.exp(p); d=np.exp(q)-np.exp(p); return np.where(p==-np.inf,np.log(-np.expm1(-np.exp(q))),A+np.log(-np.expm1(-d)))
        r=log_expit(q)+log_expit(-p)+np.log(-np.expm1(-(q-p))); return np.where(p==-np.inf,log_expit(q),np.where(q==np.inf,log_expit(-p),r))
    def nll(u):
        B=np.exp(u[0]); s=u[1]+Z@u[2:]; z=[np.where(np.isfinite(v),B*v-s,v) for v in Y]
        dens=u[0]+z[0]-(np.exp(z[0]) if law=="sev" else 2*np.logaddexp(0,z[0]))-(np.log(X[:,0]) if lg else 0)
        num=np.where(c==0,dens,gap(z[0],z[1])); den=np.where(np.isinf(z[2])&np.isinf(z[3]),0,gap(z[2],z[3])); v=-np.sum(n*(num-den)); return v if np.isfinite(v) else 1e10
    return nll,Z.shape[1]
def coords(name,p):
    p=np.array(p)
    if name=="WPH": B=p[1]; return np.r_[np.log(B),B*np.log(p[0]),-p[2:]]
    if name=="POLL": B=p[1]; return np.r_[np.log(B),B*np.log(p[0]),p[2:]]          # odds of survival multiplied
    if name in("WAFT","LLAFT"): B=p[1]; return np.r_[np.log(B),B*np.log(p[0]),-B*p[2:]]
    if name=="GumPH": return np.r_[-np.log(p[1]),p[0]/p[1],-p[2:]]
    if name=="LogisPO": return np.r_[-np.log(p[1]),p[0]/p[1],p[2:]]
def climb(f,u):
    for _ in range(3): r=minimize(f,u,method="Nelder-Mead",options=dict(maxiter=8000,maxfev=8000,xatol=1e-10,fatol=1e-13,adaptive=True)); u=r.x
    return r
if __name__=="__main__":
  for key in sorted(a.keys()&b.keys()):
    p,q=a[key],b[key]
    if p[2:-1]==q[2:-1] or len(q)!=8 or q[2]!="not proven": continue
    k,_=data(key[0]); f,d=model(k,key[1]); u=coords(key[1],q[4]); 
    if u is None: print(key,"no own likelihood"); continue
    here=f(u); r0=climb(f,u); 
    h=1e-4; n_=len(u); H=np.array([[(f(u+h*(e+g))-f(u+h*(e-g))-f(u-h*(e-g))+f(u-h*(e+g)))/(4*h*h) for g in np.eye(n_)] for e in np.eye(n_)]); ev=np.linalg.eigvalsh(H)
    r=np.random.default_rng([key[0],11]); best=min((minimize(f,u*r.uniform(-.2,1.3,n_)+r.normal(size=n_)*3,method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-7,fatol=1e-10,adaptive=True)).fun for _ in range(60)))
    print(key,"own - package %.1e"%(-here-q[3]),"further climb gains %.2e moves %.1e"%(here-r0.fun,np.max(np.abs(r0.x-u))),"bend least/most %.1e %.1e"%(ev[0],ev[-1]),"best of 60 less this %.2e"%(here-best),"u",np.round(u,1).tolist(),flush=True)
