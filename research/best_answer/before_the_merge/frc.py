# maximum_check() of frailty fits with units inspected: time, answer, and a search of my own for something higher
import importlib.util,time,sys,warnings,numpy as np,collections
warnings.simplefilter('ignore'); from scipy.optimize import minimize
s=importlib.util.spec_from_file_location('k','frk.py'); K=importlib.util.module_from_spec(s); s.loader.exec_module(K); T=time.time(); cnt=collections.Counter(); bad=[]; tt=[]
from numpy.polynomial.hermite_e import hermegauss
def nll(v,X,c,Z,inv,weib,fam,W): # log u on a fixed fine grid
    b=np.exp(v[1]) if weib else 1.; th=np.exp(v[-1]); eta=v[0]+(Z@v[2 if weib else 1:-1] if Z is not None else 0.); nu=1/th
    sd=np.sqrt(np.log1p(th)) if fam!='lognormal' else np.sqrt(th); w=np.linspace(-1,1,1201)
    lo,hi=((-12*sd-3,9*sd+1) if fam!='gamma' else (-40*max(th,sd)-2,np.log(1+60*th+12*np.sqrt(th)))); w=lo+(hi-lo)*(w+1)/2
    from scipy.special import gammaln
    ld={'gamma':nu*np.log(nu)-gammaln(nu)+nu*(w-np.exp(w)),'lognormal':-.5*np.log(2*np.pi*th)-nu*w*w/2,'inverse_gaussian':.5*np.log(nu/2/np.pi)-w/2-nu*(np.cosh(np.clip(w,-600,600))-1)}[fam]
    u=np.exp(w); H=lambda a:np.exp(eta)*np.where(a>0,a,0)**b; A,B=H(X[:,0]),H(X[:,1]); L=np.zeros((len(c),len(w)))
    k=c==1; L[k]=-np.outer(A[k],u); k=c==-1; L[k]=np.log(np.maximum(-np.expm1(-np.outer(B[k],u)),1e-300)); k=c==2; L[k]=-np.outer(A[k],u)+np.log(np.maximum(-np.expm1(-np.outer(B[k]-A[k],u)),1e-300)); k=c==0; L[k]=np.log(b*np.maximum(A[k],1e-300)/np.maximum(X[k,0],1e-300))[:,None]+w-np.outer(A[k],u)
    out=0
    for g in range(inv.max()+1): q=L[inv==g].sum(0)+ld; m=q.max(); out+=m+np.log(np.trapezoid(np.exp(q-m),w))
    return -out if np.isfinite(out) else 1e10
part=int(sys.argv[1])
for i,(n,f,*_) in enumerate(K.cases()):
    if time.time()-T>80: break
    if i%3!=part or 'failures and' in n: continue
    M,X,c,Z,inv,fam=f.__defaults__; 
    try: m=f()
    except Exception: continue
    t=time.time(); ch=m.maximum_check(); tt.append(time.time()-t); cnt[fam,ch.status]+=1
    if ch.status=='proven' or ch.maximum_exists is False:
        we=m.dist.name=='Weibull'; dp=np.ravel(m.dist_params); be=np.ravel(m.beta) if Z is not None else np.zeros(0); th=max(float(m.theta),1e-4)
        v=np.r_[-dp[1]*np.log(dp[0]),np.log(dp[1]),be,np.log(th)] if we else np.r_[np.log(dp[0]),be,np.log(th)]
        base=nll(v,X,c,Z,inv,we,fam,None); own=float(m.neg_ll()) if callable(m.neg_ll) else m.neg_ll
        best=min(minimize(nll,v+d,(X,c,Z,inv,we,fam,None),method='Nelder-Mead',options=dict(maxiter=250,fatol=1e-8)).fun for d in (0*v,np.r_[0*v[:-1],1.5]))
        if own-best>2e-5 and float(m.theta)>1e-3: bad.append((n,ch.status,own,base,best,float(m.theta)))
print(part,dict(cnt),'time of the check: median %.2f most %.2f'%(np.median(tt),max(tt)),'| higher found by more than 2e-5:',bad[:4],len(bad))
