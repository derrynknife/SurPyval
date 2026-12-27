"""Data refused for having no peak: a scan of the profile over the offset for one."""
import pickle,sys,numpy as np,warnings,time
from scipy.optimize import minimize
from scipy import stats as st
from scipy.special import gammaln,gammainc,gammaincc,log_ndtr
from collections import Counter
np.seterr(all="ignore");warnings.simplefilter("ignore")
def neg(k,y,c,p):
    a,b=p
    if k in("Weibull","LogLogistic","LogNormal"):
        z=np.exp(b)*(np.log(y)-a)
        if k=="Weibull": f,s,F=z-np.exp(z)+b-np.log(y),-np.exp(z),np.log(-np.expm1(-np.exp(z)))
        elif k=="LogLogistic": f,s,F=z-2*np.logaddexp(0,z)+b-np.log(y),-np.logaddexp(0,z),-np.logaddexp(0,-z)
        else: f,s,F=-z*z/2-.5*np.log(2*np.pi)+b-np.log(y),log_ndtr(-z),log_ndtr(z)
    elif k=="Gamma":
        K=np.exp(b); r=K/np.exp(a); f=K*np.log(r)-gammaln(K)+(K-1)*np.log(y)-r*y; s,F=np.log(gammaincc(K,r*y)),np.log(gammainc(K,r*y))
    else:
        mu,l=np.exp(a),np.exp(b); D=st.invgauss(mu/l,scale=l); f,s,F=D.logpdf(y),D.logsf(y),D.logcdf(y)
    v=-np.sum(np.where(c==0,f,np.where(c==1,s,F))); return v if np.isfinite(v) else 1e10
R=pickle.load(open(sys.argv[1],"rb")); C=Counter();T=time.time()
for k,r in R.items():
    if r["v"] is not None or "no maximum on this data" not in r["e"] or time.time()-T>float(sys.argv[2]): continue
    x,c=r["d"]["x"],r["d"]["c"]; f=x[c==0].min(); 
    if (x[c==1]<=0).any(): continue
    sp_=np.ptp(x); G=np.geomspace(1e-5,300,46)*sp_; prof=[];last=None
    for g in G:
        y=x-(f-g); q=y>0
        if (c[~q]!=1).any(): prof.append(-np.inf); continue
        yy,cc=y[q],c[q]; L=np.log(yy); 
        starts=[(np.mean(L) if k[1] not in("Gamma","InverseGaussian") else np.log(yy.mean()),b) for b in(-.5,1.,3.,6.)]+([last] if last is not None else [])
        best=min((minimize(lambda p:neg(k[1],yy,cc,p),s,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-10,maxiter=2000)) for s in starts),key=lambda z:z.fun); last=tuple(best.x); prof.append(-best.fun)
    P=np.array(prof); i=[j for j in range(1,len(P)-1) if P[j]>P[j-1]+1e-6 and P[j]>P[j+1]+1e-6 and G[j]>2e-5*sp_]
    C[k[1],"peak seen" if i else "none"]+=1
    if i: print(k,x.tolist(),c.tolist(),[(float(f-G[j]),float(P[j]),float(P[j]-P[j-1]),float(P[j]-P[j+1])) for j in i],r["e"][:150],flush=True)
print(C)
